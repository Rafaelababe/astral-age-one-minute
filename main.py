"""Entrypoint for the make.fun gate: hand in the judging sheet.

Copies keyframes.jpg (the sheet of 8 stills made from video.mp4) to
/output/entry.png (or $MAKEFUN_OUTPUT_DIR/entry.png) and prints that path.
Standard library only.
"""
import os
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"), "entry.png")

os.makedirs(os.path.dirname(OUT), exist_ok=True)
shutil.copyfile(os.path.join(HERE, "keyframes.jpg"), OUT)
print(OUT)
