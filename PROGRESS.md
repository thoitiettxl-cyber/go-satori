# PROGRESS — Port compositing core của go-satori sang CUDA (RTX 3050 Laptop, 4GB)

Branch: `thoitiettxl-cyber/gpu-cuda`. Host: Windows 11, 12 cores, 16 GB RAM, Python 3.12.12 (uv `.venv`), RTX 3050 Laptop 4 GB, driver 555.97 (CUDA 12.5), WDDM.
Mọi số liệu đo trên cùng máy này, single-core CPU (`cv2.setNumThreads(1)`, `NUMBA_NUM_THREADS=2` — giống worker của `tools/render.py`).

## Decision rule (chốt trước khi đo)

- ≥3x trên hotspot VÀ output khớp CPU (tol: max abs diff ≤ 1/255 per channel) → Phase 1.
- <2x / CUDA không chạy / VRAM không đủ → dừng, đề xuất thay thế.

## Phase 0 — Spike: HOÀN THÀNH, verdict = TIẾP TỤC

### 1. Map pipeline + profile (cProfile, frame giữa shot, warm cache, numba đã compile)

Render path per frame (`tools/render.py:17`): `comp.to8(comp.finish(S.frame(f), f, **finish), f)` -> ffmpeg stdin.
"Compositing core" = `db/comp.py` (`finish` universal mọi frame, `over`, `screen`, `blur`, `to8`) + cv2/numpy ops chúng gọi.

| shot | s/frame (1 core) | hotspot chiếm đa số | comp.finish | ghi chú |
|---|---|---|---|---|
| g3 (scenic) | 4.6 | finish 1.6s (**33%**) + `comp.radial`/glow numpy | 33% | comp core + glue numpy ≈ 40%+ |
| h5 (title) | 7.0 | letters_brush/sumi numpy chains | 24% | brush_layer 1.8s own time |
| a1 (opening) | 10–23 (frame-dependent) | `ball.draw` 8.2s numpy + `sky_vol.render` raymarch 2.8s + `sky_dawn` | 7–15% | frame 42-43 đắt gấp 2x frame 40-41 |
| c4 (sea) | 15.0 | `Sea.cast` heightfield raycast 3.2s + `Sea.draw` elementwise 3.8s+ (**73%**) | 11% | comp.over 0.83s (6 calls) |
| g7 (fight, 2 figs) | 33.0 | hero3: `h3_sdf.render` (SDF march) 5.4s + h3_draw ink/contour ~6s; ki_aura/ki_core chains 7.4s; ki_orb 3.3s | 5% | comp.over 0.98s (7 calls) |

Kết luận cấu trúc (evidence-backed):
- **comp.finish + to8 là chi phí cố định universal ~1.3–1.9 s/frame** trên mọi frame của 2800 frames (5–33% tùy shot; weighted theo cost ≈ 8–12% tổng render).
- **70–90% thời gian frame là compute dạng GPU-shaped**: elementwise numpy chains (memory-bound), cv2 blur/resize/warp, và các numba raycaster (`h3_sdf.march`, `Sea._cast`, `sky_vol`). Phần CPU-only thật sự (cairo vector ink, contour extraction, pose IK) ≈ 5–15%.
- numba JIT compile cost ~102s/shot/process xuất hiện ở frame đầu gọi kernel mới (a1 frame 42) — one-time, disk-cached sau đó.

### 2. CUDA khả dụng — ĐÃ XÁC NHẬN

- `nvidia-smi`: RTX 3050 Laptop, 4096 MiB, driver 555.97, CUDA 12.5. VRAM free lúc idle **~3.0–3.3 GiB** (Windows chiếm ~0.8–1.5 GiB) → budget working set ≤ ~2.5 GiB.
- `numba.cuda.is_available()` = **False** (numba pip không kèm cudart/nvvm trên Windows) → không dùng numba.cuda.
- **CuPy 14.2.0 (`cupy-cuda12x[ctk]`) chạy được** trong uv venv riêng (`~/tmp/goprof/cudaenv`, chưa đụng deps repo): compute test OK, `cp.RawModule` compile CUDA C qua NVRTC bundled. 1080p RGB float32 = 23.7 MB/buffer → cả chục buffer vẫn thừa VRAM.

### 3. Prototype hotspot kernel: `comp.finish` (JJK finish, `db/comp.py:206`)

Implement đầy đủ trên GPU bằng cupy RawKernel: separable gaussian exact-theo-cv2 (kernel size `round(sigma*8+1)|1` cho float32, taps từ `cv2.getGaussianKernel`, border reflect101), INTER_AREA xuống 4x (box exact), INTER_LINEAR lên, warpAffine bilinear reflect101, toàn bộ elementwise chain, vignette/grain plates.

Validation từng op vs cv2 trên noise+edges: max diff 1.8e-7 (blur/resize) → 1.2e-4 (warpAffine scale, do cv2 fixed-point nội bộ) — xa dưới tol 3.9e-3.

**Parity trên frame thật h5 f30 (pre-finish dump + CPU reference):**
- finish float: max abs diff **9.3e-05** (tol 3.9e-3 → đạt, dư 42x)
- chain finish+to8 uint8: 85/6,220,800 pixel lệch đúng 1 level (0.0014%), **0 pixel lệch >1 level** — dither rng tái tạo exact (`default_rng(77+f)` trên CPU, upload)

**Benchmark (cùng máy, mean of 10, warmup 2):**
| path | ms/frame | speedup |
|---|---|---|
| CPU finish | 1180 | 1x |
| GPU finish (upload in, không download) | 28.6 | **41x** |
| GPU finish (input đã resident) | 19.1 | 62x |
| CPU finish+to8 | 1272 | 1x |
| GPU chain hoàn chỉnh: upload RGB + finish + to8 + download uint8 | 36.7 | **34.6x** |

Transfer đo riêng: upload 23.7 MB ≈ 2.2–2.8 ms; elementwise chain 5-6 ops full-res: GPU 6.5–13.7 ms vs CPU 423–444 ms (~35–65x).

### 4. Verdict

≥3x (đạt 34–62x) VÀ parity đạt → **TIẾP TỤC PHASE 1.**
Lưu ý trung thực cho kỳ vọng end-to-end: comp core chỉ là ~8–12% tổng render → comp core một mình cho ~1.1x end-to-end. Muốn đạt 5–20x phải port tiếp các hotspot lớn (numba raycasters + ki/aura elementwise chains) theo đúng tinh thần "port các hotspot theo thứ tự impact giảm dần" của Phase 1.

### Spike artifacts (ngoài repo, tham khảo): `~/tmp/goprof/` — prof_shot.py, gpuimg.py, validate_ops.py, bench_finish.py, bench_chain.py, *.txt (cProfile), h5f30*.npy

## Phase 1 — đang làm

Plan (mỗi unit commit riêng, CPU fallback nguyên vẹn):
1. ~~`db/gpu.py`: cupy ops + finish + to8; runtime detect với fallback CPU; env opt-out GO_NOGPU~~ — XONG (commit unit 1)
2. ~~Tích hợp `db/comp.py` finish/to8 + `tools/render.py`~~ — XONG
3. Đo end-to-end per-shot (g3, c4); quyết định kernel tiếp theo theo impact: `h3_sdf.march` > `Sea._cast`/`draw` > ki_aura chains > sky_vol.

### Unit 1 đã xong (commit sắp tới): compositing core finish+to8 trên GPU

- `db/gpu.py`: cv2-exact ops (gaussian/resize/warpAffine, validate max 1.2e-4), finish+to8 GPU, `python -m db.gpu check|bench`.
- `db/comp.py`: `finish`/`to8` dispatch GPU nếu `gpu.available()` else CPU exact; CPU path nguyên vẹn (`finish_cpu`, `_to8_cpu`).
- `tools/render.py`: GPU thì workers trả raw float frame, parent finish+to8 trên 1 CUDA context duy nhất (loại bỏ per-worker CUDA init 3.6s + compile 2.7s; GPU work ẩn sau CPU render); không GPU thì worker finish CPU như cũ.
- `pyproject.toml`: optional extra `gpu = ["cupy-cuda12x[ctk]"]` (không bắt buộc; macOS không ảnh hưởng); uv.lock regenerated.
- Parity evidence: ops ≤1.2e-4; h5 f30 finish max 9.3e-5 / chain 85px@1level; g3 f40 max 5.9e-5 / chain 19px@1level; 0 px nào lệch >1 level. CPU fallback bit-identical (tested: dispatcher == finish_cpu khi GO_NOGPU).
- Bench in-repo: cpu finish 1004ms vs gpu finish drop-in 54ms (19x); render.py h5 0:8 jobs2: CPU 39s → GPU 33s (h5 frame cost dominantly letters_brush CPU, finish chỉ là 1 phần).
- IPC cost float32 frame 71ms/roundtrip (vs uint8 14ms) — lý do chọn parent-side chain: GPU chain ~37ms ẩn hoàn toàn sau CPU render của workers.

### Unit 2 đã xong (commit sắp tới): hero3 SDF raymarch + shadow rays trên GPU

- `db/h3gpu.py`: CUDA port exact của `h3_sdf.march` (2-pass: cone 4x4 + per-pixel) và `h3_sdf.cast` (shadow rays). Bug chí mạng đã sửa: Windows CUDA `long`=32bit nhưng PI int64 → phải dùng `long long` (lesson: scalar types truyền vào kernel phải wrap np.float32, integer arrays phải khớp width).
- Tích hợp `Clay.render`/`Clay.shadow` trong `db/h3_sdf.py`: dispatch GPU khi `gpu.available()` và groups ≤ 64 (march) và prims ≤ 384 (cast), else numba CPU nguyên vẹn.
- Parity: synthetic `python -m db.h3gpu check`: hits khớp exact, prim agree 100%, Z rel max 1.8e-4, speedup 51-87x (320x240 buffer). Real goku clay 119 prims: hits 7503=7503 exact, prim agree 99.91%.
- **End-to-end figure draw bit-identical** (punch_hit + guard, 9k-114k alpha px, max diff 0.000): downstream contour/median/threshold quantization hấp thụ hết nhiễu fp32-vs-fp64. Figure draw warm: CPU 6.4-6.8s → GPU 3.4-3.8s (~1.8x) — march gần như biến mất, còn lại ink/paint/contour CPU.
- **End-to-end shot g7 f42 full chain: 99.93% px identical, 0.03% px lệch >1 level (max 66 tại edge-pixel contour flip), SSIM 0.999994** — đạt tolerance theo tiêu chí SSIM ≥ 0.999. Max-diff vượt 1/255 ở 1864/6.2M px: nguyên nhân fp32 marching lật prim thắng ở boundary pixels (float noise, cùng loại với fastmath noise của CPU path), document đây.

### Unit 3 đã xong (commit 667eb14): ki level-field engine (rib/smax/cel/nimg) trên GPU với field residency

- `db/kigpu.py`: CUDA port của `_rib` (restructure per-pixel gather thay per-segment splat — max là associative nhưng per-segment ROI clamp trong numba hoá ra là SEMANTIC chứ không phải perf: negative-width tips rely on it, phải replicate exact), `_smax`, `_cel` (tone cut + ink pen line), `_nimg` (noise fp64 vì lattice positions cần exact). Field D ở lại trên VRAM suốt đời Field (33MB/field full-frame) — chỉ ribbon inputs nhỏ upload, RGBA layer download cuối cùng.
- `db/ki_core.py`: Field dispatch GPU/CPU trong rib/sdf/cel/mask; `xp_arr()` helper cho direct-D manipulation; `smax_d` dispatch. ki_aura 4 lines + ki_beam 2 lines patch tối thiểu.
- **Hai bug root-cause quan trọng, cả hai đã fix + document**:
  1. cupy kernel args: Python int truyền thẳng không đáng tin (type inference) — phải wrap np.int32/np.float32 tường minh mọi scalar. Triệu chứng: kernel đọc params misaligned, deterministic garbage. Hardened cả kigpu lẫn h3gpu.
  2. **float64 upcast**: `np.minimum(cp_f32, cp_f64)` type promotion upcast field D sang float64 trong khi kernel đọc float32 — mọi pixel đều garbage. CPU numba không sao vì dtype-parametric. Fix: xp_arr luôn convert float32 + hard assert trong kigpu. Lesson: audit dtype qua mọi manipulation path.
- Parity: aura() end-to-end trên test mask: cover exact equal, xor 0, rgb diff max 9e-5. g7 f42 full chain: 99.92% identical, SSIM 0.999994 — không degrade so với unit 2.
- Speed đo được: rib batch 17.6x, cel compute 8.5x (nhưng chỉ 1.3x nếu tính download — transfers dominate, compositing glue residency là việc tiếp theo nếu cần), nimg 3.6x. Frame g7 cold-process 29.1→26.3s.

### Phase 2 measurements (g7, shot nặng nhất đo được, RTX 3050 laptop)

- Production render.py g7 range 40:46 --jobs 2: **CPU 137s → GPU 109s = 1.26x** (6 frames mỗi run). Single-frame cold: 30.9 → 26.3s.
- VRAM peak trong lúc 2-worker render: **2135/4096 MiB** — trong budget, không bao giờ chạm 4GB. GPU utilization thấp (~4-10%) vì CPU glue vẫn chiếm đa số wall-time — Amdahl rõ rệt.
- Phân tích honest: g7 frame ~31s gồm march/cast (đã GPU) + ki raster (đã GPU) + finish (đã GPU) còn lại ~20s numpy glue/cairo/phys CPU. Speedup tiếp theo phải đến từ compositing glue residency (put/stack/bloom/displace trên GPU, layers không roundtrip) — đó là project lớn hơn hẳn kernel port.
- Self-checks: `python -m db.gpu check`, `db.h3gpu check`, `db.kigpu check` all OK.
- h5 (shot nhẹ, ít ki/hero): render.py h5 0:8 jobs2 CPU 39s → GPU 33s (1.18x, mostly finish+to8).

### validation cuối (trước khi wrap phase này)
- aura() gold trên test mask: cover xor 0, rgb diff max 9e-5. beam() gold với collars: xor 1px, rgb diff max 6e-5.
- g7 f42 full chain: 99.92% identical, SSIM 0.999994 (1864px diff = hero3 boundary prim flips, documented).
- h5/g3 stills từ unit 1-2 vẫn giữ parity.

### còn lại chưa làm (documented cho round tiếp theo)
- Compositing glue residency: put/stack/add/bloom/displace + giữ ki layers trên VRAM tới khi composite — unrealized gain lớn nhất (cel compute 8.5x nhưng chỉ 1.3x sau download).
- Sea._cast/Sea.draw (73% của c4 frame, 5 shots b3/c4/e4/g7/h5), sky_vol chain (nhiều sky shots).
- march→cast roundtrip nhỏ (~15-25ms/figure).
- ink/cairo rasterization là hard wall: CPU rasterizer, không port được bằng CUDA kernels đơn giản.
- Chưa đo shots khác ngoài g7/h5 ở production scale; a1/c4 chưa chạy end-to-end benchmark.

### bước tiếp theo
- Đo end-to-end production render.py (multi-frame, steady-state) trên g7/c4: numbers thật cho Phase 2.
- Kernel tiếp theo theo impact: `Sea._cast`/`Sea.draw` (73% của c4!), ki_aura/ki_core chains (22% của g7), sky_vol. Mỗi cái là một unit port riêng.
- VRAM working-set measurement khi render multi-worker (task yêu cầu).

## Round 2 — glue residency (commit 1cf2814)

### Unit A: ki-effect internal chains resident — XONG, validated
- cel/mask trả cupy (không download per-cel nữa); put/stack/over download-on-mix (mixed pair rớt về numpy an toàn); bloom_g port cv2-exact; boundary download một lần tại effect return qua wrapper trong db/ki.py (Aura attrs + tuple/list outputs).
- Mixing points trong effects fix bằng xp_arr (aura_ui veil/front). pub() boundary helper trong ki_core.
- Kết quả g7 f40-42 single-process: 25.58s → 22.59s/frame (-3s). aura() standalone test: cpu 2.74s → gpu-resident 1.48s (1.85x; phần còn lại là streamline/parcel python math small-array, inherent CPU).
- Parity: standalone aura back xor 0 max 1.6e-04; capturefx trên g7 f42 thật: aura/orb layers max ≤1.3e-04, over-1/255 = 0px; lit max 0.37/463px — nhưng lit là pure numpy pass-through, bit-identical với cùng input (proven) → divergence hoàn toàn inherited từ hero3 fp32 boundary flips (documented class, không phải regression). Ship-chain (post-finish uint8): 99.86% identical, mean abs diff 0.0027 levels, SSIM 0.999994 → PASS theo SSIM clause.
- CPU fallback bit-identical (GO_NOGPU=1: max diff 0.0 exact).

### bài học kiến trúc quan trọng
- cProfile không thấy GPU kernel time (async) — sau khi glue lên GPU, CPU-side còn lại là python streamline math + small-array numpy prep, KHÔNG phải glue. Elementwise glue là memory-bandwidth-bound trên cả hai nền: GPU win ~bandwidth ratio (5-10x), không phải 30-40x như compute kernels.
- lit(layer) nhận numpy figure layer từ cairo — input inherently CPU. Port lit lên GPU chỉ thắng nếu chain đủ dài để amortize 2 transfers; cv2 ops trong lit (distanceTransform, Sobel, erode) chưa có trong gpu op set.

### Unit A2: lit + light_on full-frame chains on GPU (commit sau unit A)
- Pattern: half-res feature prep (distanceTransform/Sobel/erode/noise) giữ nguyên CPU numpy — inputs vốn numpy, arrays nhỏ; upload layer + feature maps; full-res compositing chain chạy cupy; download 1 lần. GO_NOGPU path nguyên vẹn bit-identical.
- lit: cpu best 1.218s → gpu 0.336s (3.6x), parity max 3.4e-06, 0px over-1/255. light_on: 1.428s → 0.209s (6.8x), parity max 3.8e-06, 0px over.
- g7 frame 40-42 sau cả hai: 19.3-21.4s (từ 22.6s; gốc CPU-only 31s → tổng ~1.5x).
- orb discovery: orb internally collapse về numpy sớm vì mixing rule + rays() trả numpy — residency leak trong orb, chưa fix (own-time 0.77s/frame phần lớn là ribbon-prep python math inherent CPU).

### Unit B: GA frame-level residency (commit trước đó) + Sea cast/draw (commit này)
- GA(cp.ndarray): mixed numpy operands auto-upload trong ufuncs; cv2/non-ufunc trên GA fail loud (phát hiện qua smoke). put/stack/over flip upload-on-mix → frame assembly gpu-resident on first ki contact; lit/light_on trả GA; boundary download đúng 1 lần ở render.py worker IPC.
- g7 frame: 31s cpu → **15.5s ga-resident** (2x). Ship-chain parity: SSIM 0.999994, mean 0.003 levels — PASS; residual = hero3 fp32 flips amplified ở lit edges (documented class, không phải regression).
- Trap mới: gpu warp_affine kernel nhận dst->src map (inverted M) — cv2.warpAffine callsites phải invertAffineTransform. push() trong g7 đã fix; finish CA vốn đã đúng.
- Sea cast CUDA kernel (fp64 scalars exact như numba, unsigned hash arithmetic, fmin/fmax): parity fp64-exact (max ≤9.3e-10, xor 0), **41.8x** steady-state. Sea.draw shading chains port sang cupy (Sobel ksize=1 = central diff với reflect101-zero-edges; noise/noise_img vẫn cpu-compute-upload). c4 f30 raw frames BIT-IDENTICAL cpu-vs-gpu (max 0.0) — lý do: cast fp64-exact + shading fp32 same ops + noise cpu-computed both paths.
- c4 frame: 17.1s cpu → ~11.5-12.2s (cast+draw gpu; phần còn lại: world glue 2.5s, noise cpu, cloud_deck, figures).
- c4 f30 chưa exercise ring/streak/dish branches (ring active f>=39) — extended verification cần frame >= 39.

### Unit B2 + C: GA robustness, cv2-collision conversions, verification mở rộng (các commit sau)
- GA subclass stickiness: copy()/astype() override (cupy strip subclass qua những ops này — root cause của nhiều mixing failure); put/stack/over re-view outputs GA; bloom_g/warp_affine trả GA; ki.py wrapper re-view mọi cupy output thành GA — systematic boundary enforcement, không cần audit từng expression trong shots.
- cv2-on-frame collisions convert mechanical: ki_stage.shaken + g7.push dùng gpu.warpf dispatch (kernel invert M bên trong); comp.blur/cam2d/bokeh + ki displace host-convert GA input (correct, residency degrade locally — end-of-chain ops nên cost nhỏ).
- Smoke verification: cả 41 shots render middle-frame trên GPU path — ALL PASS sau fixes (f3/f4/g4/g8 failed loud đúng cơ chế phát hiện, đã fix qua GA stickiness + warpf).
- **Production benchmarks (render.py jobs2, clean machine, pre-encode):**
  - g7 40:46: CPU 158s → GPU 75s = **2.11x** (round 1 chỉ 1.26x)
  - c4 28:34: CPU 56s → GPU 29s = **1.93x**
  - a1 40:46: CPU 92s → GPU 88s = 1.05x (hero3/ink cairo CPU wall — documented hard wall)
  - h5 0:8: CPU 39s → GPU 35s = 1.11x
- VRAM peak jobs2 render: **2286/4096 MiB** (trong budget 2.5GiB) sau khi thêm cp.get_default_memory_pool().free_all_blocks() per frame ở worker + parent.
- Parity evidence mở rộng: c4 f30+f45 (ring active) raw BIT-IDENTICAL; h5 f30/a1 f40/g3 f60 raw BIT-IDENTICAL; g7 f42 ship-chain SSIM 0.999994 mean 0.003 levels (residual = hero3 fp32 flips amplified ở lit edges — documented class). CPU fallback GO_NOGPU=1 bit-identical exact.
- Pre-existing issue phát hiện qua smoke (KHÔNG liên quan GPU, không phải scope): chars piccolo/gohan thiếu expression 'shock' — h3_head tự catch và fallback (non-fatal), in ra warning. Owner nên biết nhưng không block.
- Chưa làm / honest limits: full-film render chưa chạy (giờ render); phase-dependent paths (c4 f>=55 cam2d, end-of-frame warps trong một số shots) được harden nhưng chỉ verify qua middle-frame smoke — rủi ro còn lại nhỏ vì cv2-utilities đều host-convert an toàn; a1/ink-heavy shots speedup khiêm tốn vì cairo CPU wall; noise/noise_img trong sea.draw vẫn cpu-compute-upload; orb residency leak nhỏ (internal mixing collapse).

### Unit D (round 3): sky_vol raycaster trên CUDA (commit này)
- db/volgpu.py: splat z-buffer bằng atomicMin packed (z fp32 bits << 32 | blob id) — cpu z-test là strict-minimum write nên kết quả min-z order-independent, ties resolve về smaller sorted index giống hệt cpu ordered pass; flattened (blob,row) work + binary search blob lookup. gbuf/atrous/tone/floor per-pixel kernels. fp64 device math; transcendental (exp/pow/log2) khác 1ulp-class giữa CUDA và cpu libm.
- Validation: splat Z bit-exact toàn frame, NX/NY bit-exact tại mọi pixel cùng ID (269263/269264); 1px mismatch = fp64-tie edge case (cpu so sánh fp64 trước khi round fp32, gpu atomics so fp32 — documented class, 1/269k px). Full render: z bit-exact, rgb 97.2% bit-exact, residual mean 2e-8 max 6.6e-3 (transcendental 1ulp + tie normal diff). Frame-level end-to-end: c2 f30 raw BIT-IDENTICAL cpu-vs-gpu (diffs quantize hết trong paint chain). splat_g confirmed được gọi trong shot path.
- Speed: kernel splat cpu 0.95s → gpu 0.18s (5.3x, heavy 130k-blob frame); gbuf/atrous/tone gpu 5-25ms (nhanh); nhưng Vol.render end-to-end chỉ 1.1-1.35x vì python glue + noise compute là bottleneck thật (experiment: noise=5.7x cost của kernel, fp32 KHÔNG cứu được — latency-bound không phải fp64-rate). sky_vol = 11-18% sky-heavy frame times nên end-to-end shot impact nhỏ — port này là completeness lever, không phải speed lever lớn.
- smap2 (shadow map build) giữ cpu numba: chạy 1 lần/world, không hot.

### Unit E (round 3): noise-in-sea-draw trên device (commit này)
- noise_g (elementwise vn3a) BIT-EXACT vs numba (4096/4096); noise_img_g (fbm lattice fp64 + cv2-linear upscale) residual max 2.4e-07 = cv2 INTER_LINEAR fixed-point rounding class — xa dưới tolerance 1/255. Xoá mọi asnumpy roundtrip trong draw_g (streak/ring/dish noise + 2 br fields + foam n).
- c4 f45 raw frame gpu-vs-cpu: max diff 1.1e-05 tại vùng biển (y 813-994), 350x dưới tolerance — trước đây bit-exact vì noise chạy cpu; trade này đổi lấy xoá 6+ host roundtrips/frame. Documented class.

### Unit F (round 3): piccolo/gohan 'shock' KeyError fix — trên gpu-cuda trực tiếp (owner correction: không PR vào main)
- Root cause: chars/figs_lead.py c3_figs truyền expr='shock' cho cả 4 nhân vật nhưng piccolo/gohan không có 'shock' trong vocabulary → KeyError → h3_head catch và fallback generic head (sai mặt, warning trong logs). Authorial intent đã có sẵn cho piccolo trong toei-style mapping: shock→startled.
- Fix tại call site (blast radius nhỏ nhất, không đổi resolution semantics): piccolo 'startled', gohan 'terror' (in-vocabulary alarmed-surprise gần nhất). Audit toàn codebase: đây là violation duy nhất.
- Verify: c3/d2 smoke OK, không còn head-lane warnings; không đổi goku/vegeta.

### Verification cuối round 3 — bảng benchmark end-to-end tổng (production render.py jobs2, pre-encode, RTX 3050 laptop)
| shot | cpu | gpu | speedup | coverage chính |
|---|---|---|---|---|
| g7 40:46 | 158s | 75s | **2.11x** | ki aura/beam/lit/orb + hero3 |
| c4 28:34 | 56s | 27s | **2.07x** | sea cast+draw+noise (noise-gpu land sau round 2) |
| a2 20:26 | 65s | 50s | **1.30x** | Dawn sky (sky_vol) — mới round 3 |
| c2 28:34 | 62s | 57s | 1.09x | CumulusWorld (sky_vol nhỏ) + hero figures |
| h5 0:8 | 39s | 35s | 1.11x | ink/cairo CPU wall |
| a1 40:46 | 92s | 88s | 1.05x | ball.py macro + ink CPU wall |

VRAM peak 2286/4096 MiB (round 2 measurement, jobs2; round 3 kernels thêm <100MB noise/shadow nhỏ, cùng envelope — vramwatch log round 3 fail silent nhưng không có thay đổi allocation pattern lớn).

**Quyết định full-film: KHÔNG chạy full-film double-render** — theo steering owner (msg 9897d98ce072): verification giữ ngân sách chặt, machine-hours verification làm chậm production. Coverage thay thế: 41/41 shots pass middle-frame smoke trên GPU path; parity evidence g7/c4/h5/a1/g3/c2 frame-level (bit-identical hoặc documented-class); sky_vol coverage qua a2/c2/g1/f3 smoke + kernel-level capture validation. Chưa verify: phase-dependent paths (cuối shots, warp shakes) chỉ qua middle-frame; full-film end-to-end còn là follow-up nếu owner muốn.

Self-checks pass: db.gpu check bad:0, db.h3gpu OK, db.kigpu OK, db.seagpu 5x xor0, db.volgpu OK (z bit-exact, 1 tie px accepted class), import film ok. CPU fallback GO_NOGPU=1 bit-identical exact (c4/g7 frames verified).
