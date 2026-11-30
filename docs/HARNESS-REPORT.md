# BÁO CÁO CUỐI: bộ tài liệu harness cho go-satori

**Báo cáo lịch sử, đóng băng tại PR #1.** Nó mô tả việc kiểm chứng bộ docs ban đầu, không phải trạng thái hiện tại sau các PR #2-#5; các câu hỏi mở và số liệu bên dưới phải được đọc theo mốc đó. Phần còn dùng được cho bảo trì là script kiểm path ở Pha 4a (chạy lại sau khi sửa docs).

Ngày chạy: 2026-11-29. Commit gốc: `26f28f9`. Máy chạy: Windows 11 x86_64, Git Bash, 12 nhân, 16 GB RAM, Python 3.12.12 (dựng bằng `uv`), Node 24.13.0, ffmpeg N-121623.
Nhãn dùng trong báo cáo: không nhãn = đã xác nhận bằng code hoặc bằng lệnh đã chạy; [S] = suy luận; [?] = chưa kiểm chứng.

## 1. File tạo / sửa

Chỉ thêm file tài liệu. Không đổi mã nguồn, cấu hình, dependency hay lockfile. Sau mọi lần chạy, `git status --short` chỉ còn các file tài liệu.

| File | Trạng thái | Ghi chú |
|---|---|---|
| `AGENTS.md` | tạo mới, 88 dòng | giới hạn 150 dòng |
| `CLAUDE.md` | tạo mới, 1 dòng | trỏ tới `AGENTS.md`; trước đó repo không có CLAUDE.md |
| `docs/ARCHITECTURE.md` | tạo mới | |
| `docs/DEVELOPMENT.md` | tạo mới | |
| `docs/TESTING.md` | tạo mới | |
| `docs/CONVENTIONS.md` | tạo mới | |
| `docs/DECISIONS.md` | tạo mới | |
| `docs/GOTCHAS.md` | tạo mới | gồm mục 5: vì sao phim đã sửa render kém hơn bản gốc |
| `docs/TASKS.md` | tạo mới | |
| `docs/DOMAIN.md` | tạo mới | thuật ngữ |
| `docs/HARNESS-REPORT.md` | tạo mới | chính báo cáo này |

- `README.md` giữ nguyên. Phần sai lệch của nó với code ghi ở mục 3.
- Lúc PR #1, `docs/` còn nằm trong `.gitignore` nên phải `git add -f`. Sau PR #1, owner cho bỏ dòng đó (xem mục 10).

## 2. Bảng lệnh

Mọi lệnh chạy từ gốc worktree, với `P=.mm/env/bin/python` (then call it as `$P`) và `PYTHONUTF8=1`.

### Đã xác minh (exit 0)

| Lệnh | Thời gian | Kết quả |
|---|---|---|
| `uv venv --python 3.12 .mm/env` + `uv pip install ...` + copy `python.exe`, `ffmpeg.exe`, `ffprobe.exe` vào `.mm/env/bin/` | 3 s (cache uv ấm) | |
| `$P tools/still.py g3 60` | 242 s khi cache lạnh, 11 s khi cache ấm | md5 hai lần chạy trùng nhau |
| `$P tools/still.py h5 --strip 20:26:2` | 29 s | |
| `$P tools/still.py h5 30 --raw --crop 100,100` | 10 s | |
| `$P tools/film.py --only h5 --jobs 4` (gọi `tools/render.py`) | 151 s | `out/h5.mkv` 60 frame |
| `$P tools/events.py` | 34 s | 694 event, 0 draft |
| `$P tools/look.py qa/look.jpg h5:10 h5:40 --cols 2` | 19 s | |
| `$P tools/pops.py dist/go.mp4` | 1 s | không phát hiện lỗi |
| `$P -c "import film"` | 0 s | |
| `$P -c "import shots.h5"` | 4 s | |
| `$P -m chars.goku_qa sheet` | 36 s | |
| `$P -m chars.goku_qa hands` | 62 s | |
| `$P chars/chibi_test.py line` | 5 s | chỉ ghi ảnh khi `qa/chibi/` đã tồn tại |
| `$P chars/chibi_test.py stick goku 9` | 6 s | |
| `$P -m db.ki_qa aura` | 26 s | chỉ ghi ảnh khi `qa/ki/` đã tồn tại |
| `node audio/make_score.mjs` | <1 s | `problems 5`; file `score.json` byte giống hệt HEAD |
| `node audio/cues.mjs` | 1 s | `events_draft.json` giống hệt HEAD |
| `node audio/band.mjs check` | 1 s | |
| `node audio/sfx_lib.mjs list` | 1 s | 274 effect |
| `node audio/sfx_lib.mjs one star_ignite out/x.wav '{"seed":2}'` | <1 s | |
| `node audio/sfx_measure.mjs --only star_ignite,glass_dark --csv out/sfx_measure.csv` | 2 s | |
| `node audio/sfx_spec.mjs out/sfx_only.wav qa/sfx/x.png h5:2740:2800` | 1 s | |
| `VOUT=out/stems/ node audio/voice.mjs --jobs 3` | 478 s | |
| `node audio/band.mjs all` | 753 s | |
| `node --expose-gc audio/mix.mjs` | 309 s (không có stem wordless), 379 s (có) | -14.05 LUFS, true peak -1.15 dBTP |
| `FORCE=1 $P tools/film.py --assemble --crf 16` | 27 s | `dist/go.mp4` chỉ có 108 frame hình, vì mới render mỗi h5; audio dài 118.666 s |
| `FORCE=1 $P tools/film.py --assemble --crf 16 --out dist/preview.mp4` | 27 s | `dist/go.mp4` không bị đổi (md5 giữ nguyên) |
| Script kiểm timeline: `Shot.n == film.LEN` và `cues.SHOTS == film.SHOTS` | | đúng cho cả 41 shot |

### Lỗi (nguyên nhân thật)

| Lệnh | Lỗi | Nguyên nhân |
|---|---|---|
| `$P tools/events.py` khi không có `PYTHONUTF8=1` | exit 1, `UnicodeDecodeError` cp1252 | `open()` không chỉ định encoding (`tools/events.py:7`) |
| `node audio/voice_wordless.mjs` | exit 1, `ENOENT C:\C:\...` | dùng `URL.pathname` làm đường dẫn file trên Windows (`audio/voice_wordless.mjs:46`) |
| `node audio/voice.mjs` không có `VOUT` | lỗi `ENOENT` | cùng nguyên nhân, `audio/voice.mjs:88`; tôi tái hiện bằng đúng biểu thức đó trong một lệnh node một dòng |
| `$P -m chars.goku_qa small` | exit 1, `KeyError` | mode `small` có trong docstring nhưng không có trong code |
| `$P tools/render.py h5 --every 1` | exit 2 | cờ `--every` có trong docstring nhưng không có trong parser |
| `tools/film.py --assemble` khi không có `FORCE` mà thiếu shot | exit 1 | đúng thiết kế (`tools/film.py:35`) |

- `voice_wordless` chạy được qua một shim chỉ dùng để thử: `node --import` một file nằm ngoài repo, sửa đường dẫn `/C:/` cho `fs`. Kết quả exit 0 trong 45 s.

### Chưa xác minh [?]

| Lệnh | Lý do |
|---|---|
| `micromamba create ...` (README) | máy không có micromamba |
| `$P tools/film.py --jobs 4` (toàn phim) | 41 shot; riêng một shot đã cần tới 228 s để vẽ plate lần đầu, vượt quỹ thời gian |
| `tools/sheet.sh`, `tools/rough.sh` | cần zsh, máy không có |
| `node audio/voice_fit.mjs` | sẽ ghi đè file đã track `audio/voice_vowels.mjs` |
| `look.py --film`; `mix.mjs --solo/--nosfx/...`; `voice.mjs --only` và `VL=`; `band.mjs stem/mix`; `voice_test.mjs`, `voice_lines.mjs`, `voice_cut.mjs` | chỉ đọc cú pháp từ code, chưa chạy |

## 3. Mâu thuẫn giữa tài liệu cũ và code (code thắng)

1. **`README.md`, phần Build:** lệnh dùng `./.mm/env/bin/python` và `node audio/voice.mjs ... && node audio/voice_wordless.mjs`.
   - Trên Windows, không có `bin/` và hai script voice lỗi đường dẫn.
   - Đây là vấn đề nền tảng chứ không sai trên macOS: README tự nói nó nhắm tới macOS.
2. **Docstring `tools/film.py:2`** nói chỉ render shot thiếu hoặc cũ hơn nguồn. Code thì render lại mọi shot (`tools/film.py:28-32`).
3. **Docstring `tools/render.py:1`** ghi `--every 1`. Parser không có cờ này (exit 2).
4. **`chars/goku_qa.py:1`** ghi mode `small`. Mode này không tồn tại (`KeyError`).
5. **`audio/voice.mjs:1`** nói stem dài 116.667 s. Buffer thực là 2848/24 = 118.667 s (`audio/voice.mjs:6`).
6. **`audio/cues.mjs:1`** nói script ghi `out/cue_list.txt`. Thực tế chỉ `audio/mix.mjs:60` ghi file này.
7. **Comment "Node 25"** (`audio/sfx_dsp.mjs:1`, `audio/voice_dsp.mjs:1`) lệch với README ("Node 24 or newer"). Toàn bộ chuỗi audio đã chạy được trên Node 24.13.0, nên README đúng.
8. **Docstring nhắc tới tool không có trong repo:** `tools/h3_qa.py` (`db/hero3.py:30`), `tools/hands_hero.py` (`db/hands.py:1`), `tools/voice_score.py` (`audio/voice.mjs:7`), `tools/voice_diction.py` (`audio/voice_lines.mjs:1`).
9. **`db/comp.py` có hai hàm `finish`** (dòng 118 và 206). Bản thứ hai ghi đè bản đầu, nên bản đầu là code chết.

## 4. Các điểm [?] cần owner trả lời

1. Phim làm cho ai (đối tượng người xem)? README không ghi.
2. `docs/` nằm trong `.gitignore`. Có muốn giữ như vậy không? Hiện các file docs được thêm bằng `git add -f`. Bỏ `docs/` khỏi `.gitignore` là thay đổi cấu hình nên tôi không tự làm. **Đã trả lời: có, đã làm (mục 10).**
3. Các tool nêu ở mục 3.8 (`tools/h3_qa.py`, `hands_hero.py`, `voice_score.py`, `voice_diction.py`) nằm ở đâu? Có nên đưa vào repo và allow-list không?
4. Có muốn sửa lỗi Windows trong code không? Gồm `PYTHONUTF8`/encoding trong `tools/events.py`, `URL.pathname` trong `audio/voice*.mjs`, và đường dẫn `.mm/env/bin`. Việc này nằm ngoài phạm vi docs. **Đã trả lời: có, đã làm (mục 10).**
5. Quy ước commit cho công việc mới là gì? Lịch sử chỉ có 2 commit: câu tiếng Anh, không có tiền tố, có trailer `Co-Authored-By`.
6. Lệnh micromamba của README trên macOS/Linux chưa chạy được ở đây. Owner có xác nhận nó vẫn chạy không?
7. Chưa render toàn phim (`tools/film.py --jobs 4`), nên chưa có thời gian render thật của cả phim.
8. `.agents/skills/<name>/SKILL.md` thuộc PR riêng (worker robust-variants). AGENTS.md mới chỉ giữ chỗ một dòng.
9. Race khi nhiều worker cùng ghi cache theo từng frame (d1, g1) là suy luận từ code [S]. Chưa quan sát thấy lỗi thật.
10. `db/h3_head.py` nuốt exception của module đầu nhân vật. Đã đọc code nhưng chưa tái hiện.
11. Chi phí import các shot khác ngoài h5 chưa đo.

## 5. Kiểm tra khởi đầu lạnh (Pha 4d)

Ba sub-agent (`devin/claude-sonnet-5-5`) chạy riêng từng vòng. Mỗi agent chưa từng thấy repo, `cwd` là một thư mục ngoài repo chỉ chứa bản copy `AGENTS.md`, `CLAUDE.md` và `docs/*` (heldOut). Tôi đối chiếu đáp án với code và chạy thật các test chúng viết.

| Vòng | Câu hỏi / tác vụ | Đáp án | Đúng/sai | Đã sửa trong docs |
|---|---|---|---|---|
| 1 | 6 câu tiêu chí | tóm tắt đúng mục đích, lệnh, bản đồ, quy ước, bẫy, công thức | đúng. Thiếu kết quả band/mix/assemble vì lúc đó run log còn placeholder | điền run log |
| 1 | B1: nơi chọn tiếng cho event; frame đóng dấu h5; nơi ghi JPEG | `audio/cues.mjs` + `audio/event_map.mjs`; `STAMP = 50` (`db/letters_brush.py:253`), nhưng việc h5 dùng nó chỉ là suy luận; `db/comp.py:167-169` | đúng. Mối liên kết h5 → `Satori` chưa có trong docs | thêm vào ARCHITECTURE: `shots/h5.py:2,14-15` → `Satori` |
| 1 | B2: test `db.comp.to8` | `test_comp_to8.py` | chạy thật với `PYTHONPATH=.`: in `ok`, exit 0 | thêm vào TESTING cách đặt và chạy test rời |
| 2 | 6 câu + Trunks + B1 (`CHAR_BODY`, `events.json`) | đúng. `KeyError` tại `db/hero3.py:47`; `audio/mix.mjs:27` | đúng | |
| 2 | B2: test timeline | regex giả định `n = ` nằm ở đầu dòng | sai: AssertionError ở a1, vì code viết `id = 'a1'; n = 80` trên một dòng | ghi rõ dạng khai báo này vào ARCHITECTURE; thêm danh sách shot gọi `Fig(` |
| 3 | B2 làm lại | `test_timeline.py` | chạy thật: `ok 41 shot modules checked`, exit 0 | |
| 3 | Thêm fighter mới; luồng event → sound | đúng theo code | đúng. Thiếu tên body thứ sáu (kid) và dạng export `SHOTS` của `cues.mjs` | thêm vào GOTCHAS và ARCHITECTURE |

## 6. Độ tin cậy từng file

| File | Mức | Lý do |
|---|---|---|
| `AGENTS.md` | cao | mọi lệnh đều đã chạy hoặc gắn [?]; path đã kiểm bằng script |
| `docs/DEVELOPMENT.md` | cao | là run log thật, có exit code và thời gian |
| `docs/TESTING.md` | cao | mọi check đều đã chạy, trừ các mục gắn [?] |
| `docs/GOTCHAS.md` | cao | mỗi mục có path:dòng hoặc lệnh tái hiện; phần hệ quả ở mục 5 gắn [S] |
| `docs/ARCHITECTURE.md` | cao cho luồng và contract, vừa cho mô tả nhóm module `db/` | `db/` khoảng 19k dòng: mô tả dựa vào docstring và khảo sát của sub-agent, tôi chỉ kiểm lại các dòng được trích |
| `docs/DOMAIN.md` | cao | ít khẳng định, đều có dòng nguồn |
| `docs/CONVENTIONS.md` | vừa đến cao | quy ước code đã kiểm bằng grep; quy ước commit chỉ dựa trên 2 commit |
| `docs/TASKS.md` | vừa | công thức ghép từ các bước đã kiểm; "thêm nhân vật" và "thêm shot" là [S], chưa làm thử trọn vẹn |
| `docs/DECISIONS.md` | vừa | không có ADR; nhiều lý do là suy luận [S] |

## 7. Bằng chứng Pha 4

- **4a, đường dẫn:**
  - Chạy script bên dưới trên `AGENTS.md`, `CLAUDE.md` và `docs/*` (trừ báo cáo này, vì báo cáo cố ý nhắc tên file nháp): in `clean`, exit 0. Các tên được docs ghi rõ là không tồn tại (tool mất ở mục 3.8, `package.json`, `.github/`...) nằm trong allow-list.
  - Thử negative: một file giả có `tools/nope.py` và `film.py:99`. Script bắt được cả hai; `film.py:13` hợp lệ thì qua.
  - Devin Review (trên Linux) phát hiện script bản đầu cho qua placeholder `audio/...` trong `AGENTS.md`, vì Windows bỏ dấu chấm cuối đường dẫn (`audio/...` thành `audio`). Đã sửa cả docs (`audio/<script>.mjs`) lẫn script (dòng kiểm `p.endswith('.')`).
- **4b, lệnh:** xem mục 2. Mọi lệnh trong docs đều đã chạy hoặc gắn [?].
- **4c, khẳng định:**
  - Lấy ngẫu nhiên 30 khẳng định path:dòng (seed 2026 lấy 20, seed 99 lấy 10) và đặt cạnh dòng nguồn. Cả 30 đều khớp.
  - Trong lúc kiểm, phát hiện thêm mâu thuẫn `--every` và đã ghi vào docs.
  - Các số dòng sub-agent đưa cho `db/comp.py` bị lệch (họ ghi 105/190, thực tế là 118/206). Tôi đã sửa theo `grep -n`.
- **4e, độ dài:** `AGENTS.md` có 88 dòng, dưới giới hạn 150.

Script 4a. Lưu thành `check_paths.py`, kèm file `allow.txt` cùng thư mục chứa các tên được phép vắng mặt. Chạy bằng `$P check_paths.py <repo>`; exit 0 nghĩa là sạch.

```python
import re, os, sys, glob
os.chdir(sys.argv[1] if len(sys.argv) > 1 else '.')
docs = ['AGENTS.md', 'CLAUDE.md'] + sorted(g for g in glob.glob('docs/*.md') if not g.endswith('HARNESS-REPORT.md'))  # the report names scratch files on purpose
GEN = ('out/', 'cache/', 'qa/', 'dist/', '.mm/', 'skills/', '~/', 'C:/', '/c/')
EXT = r'(?:py|mjs|json|md|sh|txt|wav|mkv|mp4|jpg|npz|npy|srt|f32|png|csv)'
pth = re.compile(r'(?<![\w./-])((?:\.?[\w.-]+/)*[\w.-]+\.' + EXT + r'|(?:\.?[\w.-]+/)+[\w.<>*%-]*)(?::(\d+(?:-\d+)?(?:,\d+(?:-\d+)?)*))?')
ALLOW = set(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'allow.txt')).read().split())
bad = []
for d in docs:
    for ln, line in enumerate(open(d, encoding='utf-8'), 1):
        for t in re.findall(r'`([^`\n]+)`', line) + re.findall(r'\]\(([^)]+)\)', line):
            for m in pth.finditer(t):
                p, lines = m.group(1), m.group(2)
                if p.startswith(('http', 'node:')) or p in ALLOW or any(c in p for c in '<>*%') or p.startswith(GEN): continue
                if '/' not in p and not os.path.exists(p) and glob.glob('**/' + p, recursive=True): continue
                if not os.path.exists(p) or p.endswith('.'):  # Windows drops trailing dots: 'audio/...' would pass as 'audio'
                    bad.append(f'{d}:{ln}: missing {p}'); continue
                if lines and os.path.isfile(p):
                    n = sum(1 for _ in open(p, encoding='utf-8', errors='replace'))
                    bad += [f'{d}:{ln}: {p}:{q} > {n}' for q in lines.split(',') if int(q.split('-')[-1]) > n]
print('\n'.join(bad) or 'clean'); sys.exit(1 if bad else 0)
```

Nội dung `allow.txt` (mỗi dòng một tên): `thoitiettxl-cyber/go-satori out.jpg out.wav package.json .github/ requirements.txt bin/ ../out/stems/ vox_wordless.wav tools/h3_qa.py tools/hands_hero.py tools/voice_score.py tools/voice_diction.py .agents/`.

## 8. Review trên PR và cách xử lý

Vòng review đầu (trên `a762e55`) nêu 8 điểm. Tôi kiểm từng điểm với code; cả 8 đều đúng và đã sửa trong commit sau:

1. Placeholder `audio/...` làm hỏng script kiểm path trên Linux: đã sửa (xem mục 7).
2. `FORCE=1` không kèm `--out` sẽ ghi đè `dist/go.mp4` bằng bản cắt thiếu: docs giờ dùng `--out dist/preview.mp4`. Đã chạy thử, exit 0 trong 27 s, md5 của `dist/go.mp4` không đổi.
3. Công thức sửa shot bỏ sót plate ở shot khác (g3 dựng bells từ a2): đã thêm bước grep `shots.<id>`.
4. `P tools/...` không chạy được khi dán vào bash: đổi thành `$P`.
5. Công thức đổi nhịp bỏ sót các mốc audio tuyệt đối: đã thêm `RISES`/`SYL` (`audio/mix.mjs:20-22`), `CUTS` (`audio/band.mjs:22`), `CUT` và vị trí scream (`audio/voice.mjs:43,57`), các frame trong `audio/voice_wordless.mjs:28-44`.
6. `events.py` exit 0 nhưng có thể đang dùng event cũ: định nghĩa xong giờ yêu cầu không có dòng `kept last good events`.
7. Dấu `|` không escape làm vỡ bảng: đã escape 4 chỗ.
8. Stem band không ghi atomic: sửa DECISIONS và CONVENTIONS (`audio/band.mjs:172` ghi thẳng file).

Vòng review thứ hai (trên `17ba464`) nêu thêm 2 điểm, cả hai đúng, đã sửa:

9. Dòng Assemble trong AGENTS.md ghi "yes" nhưng chỉ dạng `FORCE=1` đã chạy: giờ ghi rõ dạng chuẩn là [?], vì nó cần đủ 41 shot.
10. Phạm vi `stemGuard` mô tả sai: nó kiểm cả stem band lẫn vox, nhưng chỉ quanh lần đọc đầu (`audio/mix.mjs:83`); `vox_scream` được đọc lại sau đó (`audio/mix.mjs:90`). Đã sửa DECISIONS và GOTCHAS.

## 9. PR

https://github.com/thoitiettxl-cyber/go-satori/pull/1 (đã merge, commit `ba0169f`).

## 10. Cập nhật sau PR #1: sửa lỗi Windows trong code (theo trả lời của owner cho câu 2 và 4)

- Bỏ `docs/` khỏi `.gitignore`. `.agents/` không bị ignore.
- `tools/events.py`, `tools/srt.py`: mở file text bằng `encoding='utf-8'`. Trước khi sửa, cả hai exit 1 trên Windows khi không có `PYTHONUTF8`. `srt.py` cũng lỗi, nên `--assemble` cũng hỏng; lần đầu tôi không thấy vì đã đặt `PYTHONUTF8=1`.
- `audio/voice.mjs`, `audio/voice_wordless.mjs`, `audio/voice_cut.mjs`: thay `URL.pathname` bằng `fileURLToPath`.
- `tools/film.py`, `tools/render.py`, `tools/look.py`, `tools/pops.py`: dùng `.mm/env/bin/...` nếu file đó tồn tại, nên macOS giữ nguyên hành vi. Nếu không tồn tại thì dùng Python đang chạy và `ffmpeg`/`ffprobe` trên `PATH`.
- Không sửa `tools/rough.sh` và `tools/sheet.sh`: chúng là script zsh, không có cách sửa tối thiểu.
- Kiểm chứng trên Windows, không có `.mm/env/bin/`, `PYTHONUTF8` hay `VOUT`. Mọi lệnh đều exit 0, kết quả xem trong run log của `docs/DEVELOPMENT.md`:
  - md5 giống bản trước: `out/events.json` (694 event), `dist/go.en.srt`, video giải mã của `out/h5.mkv`, `dist/preview.mp4`, `qa/look.jpg`, `vox_wordless.wav` và 6/7 stem voice.
  - `vox_kids.wav` chênh tối đa 8.9e-8. Lệch này có sẵn từ trước, không do bản sửa: lần chạy `--only kids` với cùng code cũng ra md5 khác nhau, vì thứ tự cộng phụ thuộc thread nào xong trước.
- Chưa kiểm chứng trên macOS: không có máy Mac. Hành vi macOS giữ nguyên theo code, vì khi `.mm/env/bin/` tồn tại thì đường dẫn cũ vẫn được dùng.

https://github.com/thoitiettxl-cyber/go-satori/pull/1 (nhánh `thoitiettxl-cyber/docs-harness` -> `main`). Repo không có CI nên không có check nào; trạng thái review xem ở PR.
