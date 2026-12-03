"""Create a portable source archive without runtime databases or secrets."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parents[1]
EXCLUDED_PARTS={".git",".venv","runtime","__pycache__",".pytest_cache","node_modules"}


def package(destination:Path):
    destination=destination.resolve()
    if destination.is_relative_to(ROOT):
        raise ValueError("Place the archive outside the source directory")
    sources=[]
    for path in sorted(ROOT.rglob("*")):
        relative=path.relative_to(ROOT)
        if not path.is_file() or EXCLUDED_PARTS.intersection(relative.parts):
            continue
        if path.name==".env" or path.suffix in {".sqlite3",".db",".pyc"} or path.name=="release-manifest.json":
            continue
        sources.append((path,relative))
    manifest={"project":"Aster Care","version":"1.0.0", "manifest_excludes_itself":True,
              "excluded":"local runtime, virtual environments, caches, .env and database files",
              "files":[{"path":relative.as_posix(),"sha256":sha256(path.read_bytes()).hexdigest(),"bytes":path.stat().st_size} for path,relative in sources]}
    manifest_path=ROOT / "reports" / "release-manifest.json"
    manifest_path.parent.mkdir(exist_ok=True)
    manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding="utf-8")
    destination.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(destination,"w",compression=ZIP_DEFLATED,compresslevel=9) as archive:
        for path,relative in sources:
            archive.write(path,(Path(ROOT.name)/relative).as_posix())
        archive.write(manifest_path,f"{ROOT.name}/reports/release-manifest.json")
    with ZipFile(destination) as archive:
        if archive.testzip():
            raise RuntimeError("Archive integrity validation failed")
        for entry in manifest["files"]:
            blob=archive.read(f"{ROOT.name}/{entry['path']}")
            if sha256(blob).hexdigest()!=entry["sha256"]:
                raise RuntimeError("Archive manifest mismatch")
    return {"archive":str(destination),"files":len(sources)+1,"bytes":destination.stat().st_size,
            "sha256":sha256(destination.read_bytes()).hexdigest()}


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=ROOT.parent/"Aster-Care-Agent.zip")
    print(json.dumps(package(parser.parse_args().output),ensure_ascii=False,indent=2))
