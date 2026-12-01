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

### đang dở
- Vừa xong unit 1, chưa commit. Tiếp: benchmark end-to-end c4/g3, rồi port `h3_sdf.march` (16% frame cost của fight shots, 16/41 shots dùng hero3).

### bước tiếp theo
- Commit unit 1 + docs. Port h3_sdf march/cast sang CUDA (kernel self-contained, numba reference để so parity).
- Sau đó đo end-to-end g7/c4 và quyết định tiếp.
