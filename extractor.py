# extractor.py
# ─────────────────────────────────────────────────────────────────────────────
# Extracts TEXT, TABLES, IMAGES, and VIDEO blobs from .pptx files
# ─────────────────────────────────────────────────────────────────────────────

import os
import glob
from pathlib import Path
from dataclasses import dataclass, field
from typing import Optional

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

from config import PPT_FOLDER, EXTRACTED_DIR


# ── DATA CLASS ────────────────────────────────────────────────────────────────

@dataclass
class SlideContent:
    ppt_name:    str
    slide_num:   int
    texts:       list[str]  = field(default_factory=list)
    tables:      list[list] = field(default_factory=list)
    image_paths: list[str]  = field(default_factory=list)
    video_paths: list[str]  = field(default_factory=list)
    slide_title: Optional[str] = None


# ── EXTRACTOR ─────────────────────────────────────────────────────────────────

class PPTExtractor:
    """
    Extracts all content types from .pptx files.

    Usage:
        extractor = PPTExtractor()
        slides    = extractor.extract("presentation.pptx")   # single file
        slides    = extractor.extract_all("./ppts")          # whole folder
    """

    def __init__(self, output_dir: str = EXTRACTED_DIR):
        self.output_dir = output_dir
        os.makedirs(f"{output_dir}/images", exist_ok=True)
        os.makedirs(f"{output_dir}/videos", exist_ok=True)

    # ── PUBLIC ────────────────────────────────────────────────────────────────

    def extract(self, ppt_path: str) -> list[SlideContent]:
        """Extract all content from a single .pptx file."""
        prs      = Presentation(ppt_path)
        ppt_name = Path(ppt_path).stem
        slides   = []

        print(f"\n📂  Extracting: {ppt_name}  ({len(prs.slides)} slides)")

        for i, slide in enumerate(prs.slides, start=1):
            content = SlideContent(ppt_name=ppt_name, slide_num=i)
            content.slide_title = self._get_title(slide)

            for shape in slide.shapes:
                self._process_shape(shape, content, ppt_name, i)

            slides.append(content)
            print(
                f"  Slide {i:02d}: "
                f"{len(content.texts)} texts | "
                f"{len(content.tables)} tables | "
                f"{len(content.image_paths)} images | "
                f"{len(content.video_paths)} videos"
            )

        return slides

    def extract_all(self, folder: str = PPT_FOLDER) -> list[SlideContent]:
        """Extract all .pptx files from a folder."""
        ppt_files = glob.glob(f"{folder}/*.pptx")
        if not ppt_files:
            raise FileNotFoundError(f"No .pptx files found in '{folder}'")

        all_slides = []
        for ppt_path in ppt_files:
            slides = self.extract(ppt_path)
            all_slides.extend(slides)

        print(f"\n✅  Extracted {len(all_slides)} slides from {len(ppt_files)} PPT(s)\n")
        return all_slides

    # ── PRIVATE ───────────────────────────────────────────────────────────────

    def _get_title(self, slide) -> Optional[str]:
        try:
            t = slide.shapes.title
            if t and t.has_text_frame:
                return t.text_frame.text.strip()
        except Exception:
            pass
        return None

    def _process_shape(self, shape, content: SlideContent, ppt_name: str, slide_num: int):
        try:
            if shape.has_text_frame:
                # ── TEXT ──────────────────────────────────────────────────
                for para in shape.text_frame.paragraphs:
                    text = para.text.strip()
                    if text and len(text) > 3:
                        content.texts.append(text)

            elif shape.has_table:
                # ── TABLE ─────────────────────────────────────────────────
                rows = []
                for row in shape.table.rows:
                    rows.append([cell.text.strip() for cell in row.cells])
                if rows:
                    content.tables.append(rows)

            elif shape.shape_type == MSO_SHAPE_TYPE.PICTURE:
                # ── IMAGE ─────────────────────────────────────────────────
                img_path = self._save_image(shape, ppt_name, slide_num)
                if img_path:
                    content.image_paths.append(img_path)

            elif shape.shape_type == MSO_SHAPE_TYPE.MEDIA:
                # ── VIDEO ─────────────────────────────────────────────────
                video_path = self._save_video(shape, ppt_name, slide_num)
                if video_path:
                    content.video_paths.append(video_path)

        except Exception as e:
            print(f"    ⚠️  Shape error slide {slide_num}: {e}")

    def _save_image(self, shape, ppt_name: str, slide_num: int) -> Optional[str]:
        try:
            image   = shape.image
            ext     = image.ext.lower()
            if ext not in ("png", "jpg", "jpeg", "gif", "bmp"):
                ext = "png"
            path = f"{self.output_dir}/images/{ppt_name}_s{slide_num}_{shape.shape_id}.{ext}"
            with open(path, "wb") as f:
                f.write(image.blob)
            return path
        except Exception as e:
            print(f"      ⚠️  Image save failed: {e}")
            return None

    def _save_video(self, shape, ppt_name: str, slide_num: int) -> Optional[str]:
        try:
            path = f"{self.output_dir}/videos/{ppt_name}_s{slide_num}_{shape.shape_id}.mp4"
            with open(path, "wb") as f:
                f.write(shape.part.blob)
            return path
        except Exception as e:
            print(f"      ⚠️  Video save failed: {e}")
            return None
