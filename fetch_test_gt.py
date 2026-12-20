import zlib
from collections import defaultdict
from pathlib import Path
from remotezip import RemoteZip

URL = "https://sid.erda.dk/public/archives/ff17dc924eba88d5d01a807357d6614c/FullIJCNN2013.zip"
TEST_DIR = Path(r"data\GTSDB\TestIJCNN2013\TestIJCNN2013Download")
OUT_GT = Path(r"data\GTSDB\test_gt.txt")

print("Reading index & gt.txt from official FullIJCNN2013.zip...")
with RemoteZip(URL) as z:
    infos = z.infolist()
    gt_entry = [i.filename for i in infos if i.filename.lower().endswith("gt.txt")][0]
    gt_lines = z.read(gt_entry).decode("utf-8").splitlines()

    zip_map = {}
    for i in infos:
        if i.filename.lower().endswith(".ppm") and i.file_size > 1_000_000:
            zip_map[(i.file_size, i.CRC)] = Path(i.filename).name

boxes_by_full_name = defaultdict(list)
for line in gt_lines:
    line = line.strip()
    if line:
        boxes_by_full_name[line.split(";")[0]].append(line)

test_files = sorted(TEST_DIR.glob("*.ppm"))
matched = 0
out_lines = []
for p in test_files:
    data = p.read_bytes()
    full_name = zip_map.get((len(data), zlib.crc32(data) & 0xFFFFFFFF))
    if full_name:
        matched += 1
        for line in boxes_by_full_name.get(full_name, []):
            parts = line.split(";")
            parts[0] = p.name
            out_lines.append(";".join(parts))

OUT_GT.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
print(f"Matched {matched}/{len(test_files)} test images.")
print(f"Wrote {len(out_lines)} test boxes to {OUT_GT}")