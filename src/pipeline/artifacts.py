"""Base names of the artifacts each step writes to the session directory.

Every file and folder of a step starts with the step's base name; the two-digit
prefix follows the execution order so the session directory lists steps in order.
"""

GROUPING = "01_grouping"
HDR_RAW_CONVERSION = "02_hdr_raw_conversion"
HDR_ALIGNMENT = "03_hdr_alignment"
HDR_GHOST_DETECTION = "04_hdr_ghost_detection"
HDR_MERGING = "05_hdr_merging"
HDR_GHOST_REMOVAL = "06_hdr_ghost_removal"
HDR_MIXING = "07_hdr_mixing"
DUST_DETECTION = "08_dust_detection"
DUST_REMOVAL = "09_dust_removal"
STITCHING = "10_stitching"
