QHC Smart Crop for Siril  -  by Benjamin Bender   (version 1.11)
=================================================================

The Smart Crop window of Quick Hubble Creator (QHC) as a stand-alone script for Siril 1.4 or newer.

What it does
  * Turn           turns the picture (+-180 deg, 0.1 deg steps). The screen only shows the turn; the real pixels are
                   interpolated once when you apply the crop.
  * Auto crop      the frame starts inside the empty (black) borders of stacks and mosaics.
  * Show noise     soft coloured carpet: green = little noise, red = most noise (on by default).
  * Smart Crop     finds the turn at which one rectangle covers the largest area with good noise.
  * Aspect ratio   Free, Original, 1:1, 5:4, 4:5, 4:3, 3:4, 3:2, 2:3, 16:9, 9:16.
  * Plate solve    after the crop Siril's plate solver runs when the result has no valid solution (after a turn, or when the
                   image was not solved before).  "Let Siril flip the image" (off by default): Siril may flip a mirrored
                   image while solving; off = the image stays as you see it in the window.

Setup
  1. Siril -> Preferences -> Scripts: add the folder that holds QHC_SmartCrop.py.
  2. Load an image, then Scripts -> Python Scripts -> QHC_SmartCrop.py.
  3. The first start installs PySide6, opencv-python and scipy through Siril (internet needed once).

Apply
  * Without a turn Siril's own "crop" command is used: header, file name and plate solution stay valid.
  * With a turn the pixels are turned and cut in one step (one interpolation); Siril's plate solver then solves the image again.
  * If Siril keeps the old size, the result is written next to the original as <name>_qhccrop.fit (plate solution moved
    onto the new pixels) and loaded.  Save it under your own name.
  * Undo with Ctrl+Z in Siril.

Support:  https://ko-fi.com/skorpid

-----------------------------------------------------------------------------------------------------------------------
LICENSE  (English)
Copyright (c) 2026 Benjamin Bender. All rights reserved.

1. You may use this script free of charge, including in your own workflow, and pass it on UNCHANGED - with this license text
   and the author's name - as long as you do not charge for it.
2. You may NOT build the script or parts of its code into other programs or scripts, and you may NOT present it, changed or
   unchanged, as your own work. No selling, no renaming, no removing the author's name or the Ko-fi link.
3. Pictures you make with it belong to you.
4. Third-party components (Siril / sirilpy, PySide6, NumPy, SciPy, OpenCV, Astropy) stay under their own licenses.
5. No warranty: the script is provided "as is". The author is not liable for damages, as far as the law allows.
6. Other uses (commercial use, contributions): starlog.developer@gmail.com

LIZENZ  (Deutsch)
Copyright (c) 2026 Benjamin Bender. Alle Rechte vorbehalten.

1. Du darfst das Skript kostenlos benutzen, auch im eigenen Workflow, und UNVERÄNDERT weitergeben - mit diesem Lizenztext
   und dem Namen des Autors - solange du nichts dafür verlangst.
2. Nicht erlaubt: das Skript oder Teile des Codes in andere Programme oder Skripte einzubauen, und es (verändert oder
   unverändert) als eigenes Werk auszugeben. Kein Verkauf, keine Umbenennung, kein Entfernen von Autorname oder Ko-fi-Link.
3. Bilder, die du damit erstellst, gehören dir.
4. Komponenten Dritter (Siril / sirilpy, PySide6, NumPy, SciPy, OpenCV, Astropy) bleiben unter ihren eigenen Lizenzen.
5. Keine Gewährleistung: Das Skript wird "wie besehen" bereitgestellt. Der Autor haftet nicht für Schäden, soweit das Gesetz
   das zulässt.
6. Andere Nutzungen (kommerziell, Mitarbeit): starlog.developer@gmail.com
