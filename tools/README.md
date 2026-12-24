# Making a new page

1. `python3 tools/restore.py photo.jpg restored.jpg [cast]` — gentle cleanup for old scanned prints
   (fade/cast correction, grain removal, enlarge to 1600px, light sharpen). `cast` 0–1, default 0.5;
   lower it if the result looks too cool or minty. Skip this step for modern phone photos.
2. `python3 tools/make_detailed.py restored.jpg work/<id> --width 1600 --scale 45 --min-size 90 --min-radius 4 --colors 150`
   (for portrait photos, use a width that makes the long side 1600).
3. Package into `pages/<id>/` and add an entry to `MANIFEST` in `index.html` (palette is shuffled so
   neighbouring swatches differ; label sizes are stored as inscribed radius).
