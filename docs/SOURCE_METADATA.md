# Quran Source Metadata

## Source Overview

- **Source:** Tanzil Project (`http://tanzil.net`)
- **Text Edition:** Tanzil Quran Text — Uthmani, Version 1.1
- **Local Raw File Path:** `data/raw/quran/tanzil_uthmani_v1.1.txt.txt`
- **Character Encoding:** UTF-8 (no BOM)
- **SHA-256 Checksum:** `aa0bf9278a177a12e6d9bef621ce37a1d24fa35168b5ae9c13ebcbe01e3686cf`

## Source File Format

- **Data lines:** Pipe-separated `surah|ayah|text`
  - `surah`: 1-based Surah integer (`1` to `114`)
  - `ayah`: 1-based sequential Ayah integer within each Surah
  - `text`: Original Uthmani Arabic display text
- **Non-data lines:** Blank lines and `#`-prefixed comment lines (including the trailing copyright/license block).

## Expected Structural Counts

- **Total Surahs:** 114
- **Total Ayahs:** 6,236
- **First Ayah ID:** `1:1`
- **Last Ayah ID:** `114:6`
- **Al-Fatiha (Surah 1) Ayahs:** 7
- **Al-Baqarah (Surah 2) Ayahs:** 286

## Verbatim Copyright and License Notice

Copied verbatim from `data/raw/quran/tanzil_uthmani_v1.1.txt.txt`:

```text
# PLEASE DO NOT REMOVE OR CHANGE THIS COPYRIGHT BLOCK
#====================================================================
#
#  Tanzil Quran Text (Uthmani, Version 1.1)
#  Copyright (C) 2007-2026 Tanzil Project
#  License: Creative Commons Attribution 3.0
#
#  This copy of the Quran text is carefully produced, highly 
#  verified and continuously monitored by a group of specialists 
#  at Tanzil Project.
#
#  TERMS OF USE:
#
#  - Permission is granted to copy and distribute verbatim copies 
#    of this text, but CHANGING IT IS NOT ALLOWED.
#
#  - This Quran text can be used in any website or application, 
#    provided that its source (Tanzil Project) is clearly indicated, 
#    and a link is made to tanzil.net to enable users to keep
#    track of changes.
#
#  - This copyright notice shall be included in all verbatim copies 
#    of the text, and shall be reproduced appropriately in all files 
#    derived from or containing substantial portion of this text.
#
#  Please check updates at: http://tanzil.net/updates/
#
#====================================================================
```

## Source Attribution and Project Handling Rules

1. **Read-Only Raw Source:** Never modify, normalize, reformat, rename, or move `data/raw/quran/tanzil_uthmani_v1.1.txt.txt` without explicit project approval.
2. **Exact Arabic Display Text Preservation:** The Uthmani Arabic display text parsed from the Tanzil file must be preserved verbatim (`surah|ayah|text`). Any future search/matching normalization must be stored separately and must never alter or replace the original Uthmani display text.
3. **Integrity Verification:** Always verify the file against the expected SHA-256 checksum (`aa0bf9278a177a12e6d9bef621ce37a1d24fa35168b5ae9c13ebcbe01e3686cf`) and structural counts before ingestion or downstream processing.
4. **Attribution & License Compliance:** Clearly credit **Tanzil Project** as the source, include a link to `tanzil.net` (`http://tanzil.net/updates/`), and preserve the Creative Commons Attribution 3.0 copyright and license notice in any verbatim copies or derived files containing substantial portions of this text.
