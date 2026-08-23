"""Export the editable poster deck as a vector-preserving A0 PDF."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

from pypdf import PdfReader


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "output" / "poster" / "aim_ac_poster.pptx"
TARGET = ROOT / "output" / "pdf" / "poster.pdf"


def find_soffice() -> str:
    """Return a usable LibreOffice command without assuming one installation."""
    for command in ("soffice", "libreoffice"):
        executable = shutil.which(command)
        if executable:
            return executable

    macos_binary = Path("/Applications/LibreOffice.app/Contents/MacOS/soffice")
    if macos_binary.is_file():
        return str(macos_binary)
    raise RuntimeError("LibreOffice is required to export the vector poster PDF")


def main() -> None:
    if not SOURCE.is_file():
        raise FileNotFoundError(f"Poster deck not found: {SOURCE}")

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="aim-ac-poster-") as workspace:
        workspace_path = Path(workspace)
        profile = workspace_path / "libreoffice-profile"
        export_dir = workspace_path / "export"
        cache_dir = workspace_path / "cache"
        profile.mkdir()
        export_dir.mkdir()
        cache_dir.mkdir()

        subprocess.run(
            [
                find_soffice(),
                f"-env:UserInstallation={profile.as_uri()}",
                "--headless",
                "--convert-to",
                "pdf",
                "--outdir",
                str(export_dir),
                str(SOURCE),
            ],
            check=True,
            env={**os.environ, "XDG_CACHE_HOME": str(cache_dir)},
        )

        generated = export_dir / f"{SOURCE.stem}.pdf"
        reader = PdfReader(str(generated))
        if len(reader.pages) != 1:
            raise RuntimeError("Poster export must contain exactly one page")

        page = reader.pages[0]
        width = float(page.mediabox.width)
        height = float(page.mediabox.height)
        expected = (2383.94, 3370.39)
        if abs(width - expected[0]) > 1 or abs(height - expected[1]) > 1:
            raise RuntimeError(
                f"Poster export is not A0 portrait: {width:.2f} x {height:.2f} pt"
            )
        shutil.copyfile(generated, TARGET)


if __name__ == "__main__":
    main()
