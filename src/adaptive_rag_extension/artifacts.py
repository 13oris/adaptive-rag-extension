import shutil
import subprocess
import tarfile
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory

from .io import digest, read_json, write_json


def download(entry, destination, checkout=None):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if digest(destination) == entry["sha256"]:
            return
        raise ValueError(f"Existing archive fails SHA-256: {destination}")
    partial = destination.with_suffix(destination.suffix + ".part")
    remaining = entry["bytes"] - (partial.stat().st_size if partial.exists() else 0)
    if shutil.disk_usage(destination.parent).free < max(remaining, 0) + 16_000_000:
        raise OSError(f"Insufficient disk space for {destination}")
    if checkout is not None:
        shutil.copyfile(checkout / destination.name, partial)
    elif remaining > 0:
        subprocess.run(
            ["curl", "--fail", "--location", "--silent", "--show-error",
             "--retry", "3", "--continue-at", "-", "--output", str(partial), entry["url"]],
            check=True,
        )
    if partial.stat().st_size != entry["bytes"] or digest(partial) != entry["sha256"]:
        raise ValueError(f"Archive integrity check failed: {partial}; remove the invalid partial before retrying")
    partial.replace(destination)


def safe_extract(archive, destination, max_size):
    with tarfile.open(archive, "r:gz") as bundle:
        members = bundle.getmembers()
        names = set()
        for member in members:
            name = PurePosixPath(member.name)
            if (name.is_absolute() or ".." in name.parts or "\\" in member.name
                    or name.as_posix().casefold() in names or not (member.isfile() or member.isdir())):
                raise ValueError(f"Unsafe archive entry: {member.name}")
            names.add(name.as_posix().casefold())
        size = sum(member.size for member in members)
        if size != max_size or shutil.disk_usage(destination).free < size + 16_000_000:
            raise ValueError(f"Unexpected unpacked size or insufficient disk: {archive}")
        bundle.extractall(destination, members=members, filter="data")
    return {"members": len(members), "unpacked_bytes": size}


def prepare(manifest, data_root, checkout=None):
    manifest = read_json(manifest)
    expanded = data_root / "raw" / "expanded"
    expanded.mkdir(parents=True, exist_ok=True)
    inventory = {}
    for name, entry in manifest["archives"].items():
        archive = data_root / "raw" / "archives" / name
        download(entry, archive, checkout)
        marker = expanded / f".{name}.json"
        if marker.is_file() and read_json(marker)["sha256"] == entry["sha256"] and (expanded / entry["root"]).is_dir():
            inventory[name] = read_json(marker)
            continue
        target = expanded / entry["root"]
        if target.exists():
            raise ValueError(f"Unverified extraction exists at {target}; move it before retrying")
        with TemporaryDirectory(dir=expanded) as stage:
            info = safe_extract(archive, Path(stage), entry["unpacked_bytes"])
            target.parent.mkdir(parents=True, exist_ok=True)
            (Path(stage) / entry["root"]).replace(target)
        inventory[name] = {"url": entry["url"], "bytes": entry["bytes"], "sha256": entry["sha256"], **info}
        write_json(marker, inventory[name])
    return inventory
