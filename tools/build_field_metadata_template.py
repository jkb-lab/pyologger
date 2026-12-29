"""Build the offline field-metadata Excel template for emperor penguin deployments
(Penguin Ranch, McMurdo, Antarctica).

Produces a workbook with:
  - Deployment tab: wide-format, one column per individual, fields down column A.
    One row per logger manufacturer/family ("which used?") with a colored,
    in-cell dropdown listing that family's Logger IDs + "None" (plus
    start/stop time and an auto-generated expected filename stem), instead of
    a separate used?/start/stop block per physical logger.
  - Observations tab: long-format event log (one row per observation), matching
    DataReader.import_notes()'s authoritative Notes.xlsx shape (date, time, type,
    key, value, duration, short_description, long_description) plus an
    organism_id column, so this tab can be sliced per-individual and dropped
    straight into each deployment's 01_raw-data/<deployment>_00_Notes.xlsx
    once back online.
  - Logger Procedures tab: one row per attach/removal/readjustment event for a
    specific logger (Notion's Procedure DB has a Procedure Type field with
    exactly these values -- attachment/removal/instrument-adjustment -- but
    it's animal-level with no Logger ID column, and the separate Attachment DB
    is static config with no datetime fields; neither supports a per-logger
    timestamped event log today, so this tab stands alone pending a future
    Notion schema addition).
  - Codes tab: reference list of observation type codes + descriptions, and the
    fixed logger/montage list, so field staff aren't guessing free-text values.

This is a field *capture* tool, not a Notion write path -- it deliberately
does not touch Notion. Once back online, these sheets are read and
transcribed into Notion (Deployment/Recording/Logger/Observation/Procedure
DBs) and into each deployment's Notes.xlsx by hand or a future transcription
script.

Usage:
    python3 tools/build_field_metadata_template.py [--out PATH] [--n-individuals N]
"""
import argparse
import os

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

WORKFLOW_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(WORKFLOW_DIR)
DEFAULT_OUT = os.path.join(PROJECT_ROOT, "templates", "field_metadata_template.xlsx")

LOCALITY = "Penguin Ranch, McMurdo Sound, Antarctica"
TIME_ZONE = "Antarctica/McMurdo"
SPECIES = "Aptenodytes forsteri (emperor penguin)"

# Logger families in scope for this field season, one row per Manufacturer.
# Rather than one used?/start/stop/filename block per physical unit, each
# family collapses to a single dropdown row ("which one, if any, did we
# use?") -- field staff pick a Logger ID or "None" instead of ticking/
# unticking several boxes, which is both faster to fill in and matches how a
# deployment actually uses at most one unit per manufacturer. "Manufacturer"/
# "Montage ID" are carried through verbatim so the offline sheet transcribes
# directly into Logger DB/Recording DB fields later -- see
# pyologger/montage_log.json for the montage definitions and AGENTS.md for
# the add-logger-format workflow that created them.
LOGGER_FAMILIES = [
    {
        "Manufacturer": "Manitty", "Montage ID": "hr-montage_V3",
        "Logger IDs": ["MN-05", "MN-06"],
        "Fill": "DDEBF7",  # light blue
    },
    {
        "Manufacturer": "Little Leonardo", "Montage ID": "ll-velocity-tag_V1",
        "Logger IDs": ["LL-04", "LL-05", "LL-06"],
        "Fill": "E2EFDA",  # light green
    },
    {
        "Manufacturer": "Abbott", "Montage ID": "istat-cg4-cg8_V1",
        "Logger IDs": ["IS-01"],
        "Fill": "FCE4D6",  # light orange
    },
    {
        "Manufacturer": "CATS", "Montage ID": "cats-video-montage_V1",
        "Logger IDs": ["CC-35", "CC-96"],
        "Fill": "FFF2CC",  # light yellow
    },
    {
        # No raw-file importer exists for this device yet (see
        # add-logger-format skill) -- it's logged as used/unused only, no
        # start/stop/filename expected.
        "Manufacturer": "Manual (Blood Sampler)", "Montage ID": "N/A",
        "Logger IDs": ["BS-01"],
        "Fill": "EAD1DC",  # light pink
    },
]

# Flat lookup used by the test-data block and Codes tab.
LOGGERS = [
    {"Logger ID": lid, "Manufacturer": family["Manufacturer"], "Montage ID": family["Montage ID"]}
    for family in LOGGER_FAMILIES
    for lid in family["Logger IDs"]
]

# Example/placeholder values shown in column B to guide entry formatting.
# Organism DB field reference (from Notion): Organism ID is the formal
# species-code + number id (e.g. "apfo-001"); Project ID is a free-text field
# nickname with no enforced format (e.g. "MrsDash", "FAL12") -- see Notion
# Organism DB. Test/simulated rows use an Organism ID that will never collide
# with a real Notion Organism ID (e.g. "apfo-test1") and are never written
# back to Notion.
EXAMPLES = {
    "Organism ID": "apfo-001",
    "Project ID": "MrsDash",
    "Date (YYYY-MM-DD)": "2026-11-14",
    "Recorder initials": "JKB",
    "Capture time": "YYYY-MM-DD HH:MM:SS",
    "Release time": "YYYY-MM-DD HH:MM:SS",
    "Mass (kg)": "23.5",
    "Deployment notes": "Free text — ice conditions, behavior, anything unusual",
    "which used?": "pick from dropdown, or None",
    "which used? (2nd unit)": "pick from dropdown, or None (only if a 2nd unit of this manufacturer was used at the same time)",
    "start time": "YYYY-MM-DD HH:MM:SS",
    "stop time": "YYYY-MM-DD HH:MM:SS",
    "filename stem": "auto-filled from Date + Organism ID + the logger picked above",
}

NONE_OPTION = "None"

OBSERVATION_CODES = [
    ("restraint", "Animal captured and restrained for instrumentation/sampling (duration event)."),
    ("logger_on_animal", "Window when logger(s) were attached and recording (duration event; note which logger IDs in description)."),
    ("blood_draw", "Blood sample taken (point event; note cartridge/tube and site in description)."),
    ("release", "Animal released back to colony/water (point event)."),
    ("recapture", "Animal recaptured to retrieve logger(s) (point event)."),
    ("logger_removed", "Logger(s) removed from animal (point event; note which logger IDs)."),
    ("dive_start", "Observed start of a dive (point event; pair with dive_end)."),
    ("dive_end", "Observed end of a dive (point event; pair with dive_start)."),
    ("dive_manual", "A dive noted by eye without separate start/end timestamps (point event; depth/duration estimate in value/description if known)."),
    ("feeding", "Observed feeding event (point or duration event)."),
    ("surface_interval", "Extended surface resting interval between dives (duration event)."),
    ("behavior_other", "Any other notable behavior not covered above (point or duration event; describe fully in long_description)."),
    ("equipment_issue", "Logger malfunction, attachment failure, or other equipment problem (point event; describe in long_description)."),
    ("weather_note", "Notable weather/ice/visibility condition affecting observation (point event)."),
]

NOTES_COLUMNS = [
    "organism_id", "date", "time", "type", "key", "value", "duration",
    "short_description", "long_description",
]

NOTES_EXAMPLE_ROW = [
    "apfo-001", "2026-11-14", "09:00:00", "point", "release", "", "0",
    "animal released", "Released to water after instrumentation",
]

# Procedure Type values match Notion's Procedure DB select field exactly
# (attachment/removal/instrument-adjustment are real option values there
# today; animal-pickup/animal-dropoff are also valid but are animal-level,
# not logger-level, so omitted from this logger-specific dropdown). Notion's
# Procedure DB has no Logger ID column and the separate Attachment DB has no
# datetime fields, so there's no existing per-logger timestamped event log to
# match -- this tab's shape (Logger ID, Procedure Type, Datetime, Notes) is
# new, built to transcribe cleanly into Procedure DB once a Logger ID
# relation is added there, not because it already mirrors one.
PROCEDURE_TYPES = ["attachment", "removal", "instrument-adjustment"]

PROCEDURES_COLUMNS = ["organism_id", "logger_id", "procedure_type", "date", "time", "notes"]

PROCEDURES_EXAMPLE_ROW = [
    "apfo-001", "LL-04", "attachment", "2026-11-14", "08:55:00",
    "Taped dorsally behind head; good contact, no adjustment needed",
]

HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True)
SECTION_FILL = PatternFill(start_color="D9E1F2", end_color="D9E1F2", fill_type="solid")
SECTION_FONT = Font(bold=True)
LOCKED_FILL = PatternFill(start_color="F2F2F2", end_color="F2F2F2", fill_type="solid")


def _autosize(ws, widths):
    for col_idx, width in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(col_idx)].width = width


def build_deployment_sheet(wb, n_individuals: int, test_columns: dict | None = None):
    """Build the Deployment tab.

    Column layout: A = field name, B = example/placeholder (guides entry
    format, never read by any pipeline), C.. = one column per individual.

    test_columns: optional {individual_index (0-based): {field_label: value}}
    to pre-populate specific individual columns with real values (e.g. from
    simulated data), for pyologger test runs that are never written back to
    Notion. Values are matched by exact field label as passed to write_field.
    """
    ws = wb.active
    ws.title = "Deployment"

    ws["A1"] = "Field Deployment Metadata"
    ws["A1"].font = Font(bold=True, size=14)
    ws["A2"] = f"{LOCALITY}  |  {SPECIES}  |  Time zone: {TIME_ZONE} (same for all individuals)"
    ws["A2"].font = Font(italic=True, size=10)

    header_row = 4
    ws.cell(row=header_row, column=1, value="Field").font = HEADER_FONT
    ws.cell(row=header_row, column=1).fill = HEADER_FILL
    example_cell = ws.cell(row=header_row, column=2, value="Example / format")
    example_cell.font = HEADER_FONT
    example_cell.fill = HEADER_FILL
    example_cell.alignment = Alignment(horizontal="center")
    for i in range(n_individuals):
        col = 3 + i
        cell = ws.cell(row=header_row, column=col, value=f"Individual {i + 1}")
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL
        cell.alignment = Alignment(horizontal="center")

    row = header_row + 1
    test_columns = test_columns or {}

    def write_section(title):
        nonlocal row
        cell = ws.cell(row=row, column=1, value=title)
        cell.font = SECTION_FONT
        cell.fill = SECTION_FILL
        ws.cell(row=row, column=2).fill = SECTION_FILL
        for i in range(n_individuals):
            ws.cell(row=row, column=3 + i).fill = SECTION_FILL
        row += 1

    def write_field(label, prefill=None, example_key=None):
        nonlocal row
        ws.cell(row=row, column=1, value=label)
        example_val = EXAMPLES.get(example_key or label)
        if example_val is not None:
            ex_cell = ws.cell(row=row, column=2, value=example_val)
            ex_cell.font = Font(italic=True, color="808080")
        if prefill is not None:
            for i in range(n_individuals):
                c = ws.cell(row=row, column=3 + i, value=prefill)
                c.fill = LOCKED_FILL
        for i in range(n_individuals):
            override = test_columns.get(i, {}).get(label)
            if override is not None:
                ws.cell(row=row, column=3 + i, value=override)
        this_row = row
        row += 1
        return this_row

    write_section("Individual / deployment identity")
    organism_id_row = write_field("Organism ID")
    project_id_row = write_field("Project ID")
    date_row = write_field("Date (YYYY-MM-DD)")
    write_field("Locality", prefill=LOCALITY)
    write_field("Time Zone", prefill=TIME_ZONE)
    write_field("Species", prefill=SPECIES)
    write_field("Recorder initials")
    write_field("Capture time")
    write_field("Release time")
    write_field("Mass (kg)")
    notes_row = write_field("Deployment notes")

    row += 1
    write_section("Loggers used (pick which one, if any, per family)")
    # family label -> {"which": row, "which2": row, "start": row, "stop": row, "filename": row}
    family_rows = {}

    for family in LOGGER_FAMILIES:
        options = [NONE_OPTION] + family["Logger IDs"]
        fill = PatternFill(start_color=family["Fill"], end_color=family["Fill"], fill_type="solid")

        def write_family_field(label, example_key=None):
            nonlocal row
            cell = ws.cell(row=row, column=1, value=label)
            cell.fill = fill
            example_val = EXAMPLES.get(example_key or label)
            if example_val is not None:
                ex_cell = ws.cell(row=row, column=2, value=example_val)
                ex_cell.font = Font(italic=True, color="808080")
                ex_cell.fill = fill
            for i in range(n_individuals):
                ws.cell(row=row, column=3 + i).fill = fill
            this_row = row
            row += 1
            return this_row

        # One dropdown per family listing "None" + its own Logger IDs, so e.g.
        # the Little Leonardo row offers LL-04/LL-05/LL-06 while the CATS row
        # separately offers CC-35/CC-96 -- not one giant shared list across
        # every family. Excel dropdowns are single-select only (no real
        # multi-select/checkbox-list), so a deployment using 2 units of the
        # same manufacturer at once (e.g. LL-04 AND LL-05 simultaneously) gets
        # its own "(2nd unit)" dropdown row, with the same options, rather
        # than trying to cram two IDs into one cell.
        which_row = write_family_field(f"{family['Manufacturer']} — which used?", example_key="which used?")
        which2_row = write_family_field(
            f"{family['Manufacturer']} — which used? (2nd unit)", example_key="which used? (2nd unit)"
        )
        start_row = write_family_field(f"{family['Manufacturer']} — start time", example_key="start time")
        stop_row = write_family_field(f"{family['Manufacturer']} — stop time", example_key="stop time")
        filename_row = write_family_field(
            f"{family['Manufacturer']} — expected filename stem", example_key="filename stem"
        )
        family_rows[family["Manufacturer"]] = {
            "which": which_row, "which2": which2_row, "start": start_row, "stop": stop_row,
            "filename": filename_row, "options": options,
        }

        for dv_row in (which_row, which2_row):
            dv = DataValidation(type="list", formula1=f'"{",".join(options)}"', allow_blank=True)
            ws.add_data_validation(dv)
            for i in range(n_individuals):
                col_letter = get_column_letter(3 + i)
                dv.add(f"{col_letter}{dv_row}")

        # Apply any test-data override after the dropdown/fill are in place,
        # same convention as write_field: match by exact row label.
        for i in range(n_individuals):
            for label, target_row in (
                (f"{family['Manufacturer']} — which used?", which_row),
                (f"{family['Manufacturer']} — which used? (2nd unit)", which2_row),
                (f"{family['Manufacturer']} — start time", start_row),
                (f"{family['Manufacturer']} — stop time", stop_row),
            ):
                override = test_columns.get(i, {}).get(label)
                if override is not None:
                    ws.cell(row=target_row, column=3 + i, value=override)

    # Expected filename stem: "<date>_<organism_id>_<logger_id>_001", matching
    # the shared prefix every importer's raw files use before their own
    # manufacturer-specific suffix/extension (see DataReader._collect_raw_files
    # / choose_importer in pyologger/load_data/datareader.py) -- e.g.
    # "2026-11-14_apfo-001_LL-04_001" is the stem under LL-04's per-channel
    # "...-Depth.TXT" etc. Only DataReader's substring match on the literal
    # Logger ID actually matters for ingestion, so this is a rename-target
    # reference, not a strict filename DataReader enforces. Builds one stem
    # per unit picked ("which used?" and "which used? (2nd unit)") and joins
    # both with "; " when two units are in use at once; blank for a unit whose
    # dropdown is "None"/blank. The Date field is entered as plain text
    # ("YYYY-MM-DD" per its own header), so this concatenates it directly with
    # & rather than TEXT(), which would mis-format it if Excel ever
    # auto-detects the cell as a real date/datetime value instead of text.
    for family_label, rows in family_rows.items():
        for col in range(3, 3 + n_individuals):
            col_letter = get_column_letter(col)
            date_ref = f"{col_letter}{date_row}"
            organism_ref = f"{col_letter}{organism_id_row}"
            which_ref = f"{col_letter}{rows['which']}"
            which2_ref = f"{col_letter}{rows['which2']}"
            stem1 = (
                f'IF(OR({which_ref}="",{which_ref}="{NONE_OPTION}"),"",'
                f'{date_ref}&"_"&{organism_ref}&"_"&{which_ref}&"_001")'
            )
            stem2 = (
                f'IF(OR({which2_ref}="",{which2_ref}="{NONE_OPTION}"),"",'
                f'{date_ref}&"_"&{organism_ref}&"_"&{which2_ref}&"_001")'
            )
            formula = (
                f'=IF(AND({stem1}<>"",{stem2}<>""),{stem1}&"; "&{stem2},'
                f'IF({stem1}<>"",{stem1},{stem2}))'
            )
            ws.cell(row=rows["filename"], column=col, value=formula)

    ws.freeze_panes = "C5"
    _autosize(ws, [40, 26] + [20] * n_individuals)
    ws.column_dimensions["A"].width = 44

    return {
        "organism_id_row": organism_id_row,
        "project_id_row": project_id_row,
        "notes_row": notes_row,
        "family_rows": family_rows,
    }


def build_observations_sheet(wb, n_rows: int = 200, test_rows: list | None = None):
    """Build the Observations tab.

    Row 4 = header, row 5 = greyed-out example row (format guide, not real
    data), row 6+ = entry rows. test_rows (list of dicts keyed by
    NOTES_COLUMNS names) are written starting at row 6 for pyologger test
    runs; left empty for the blank field template.
    """
    ws = wb.create_sheet("Observations")
    ws["A1"] = "Observation Log"
    ws["A1"].font = Font(bold=True, size=14)
    ws["A2"] = "One row per observation. See 'Codes' tab for the key list. Fill organism_id to match the Deployment tab's Organism ID."
    ws["A2"].font = Font(italic=True, size=10)

    header_row = 4
    for col_idx, col_name in enumerate(NOTES_COLUMNS, start=1):
        cell = ws.cell(row=header_row, column=col_idx, value=col_name)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL

    example_row_idx = header_row + 1
    for col_idx, val in enumerate(NOTES_EXAMPLE_ROW, start=1):
        cell = ws.cell(row=example_row_idx, column=col_idx, value=val)
        cell.font = Font(italic=True, color="808080")

    type_dv = DataValidation(type="list", formula1='"event,point,state"', allow_blank=True)
    ws.add_data_validation(type_dv)
    key_dv = DataValidation(type="list", formula1=f"=Codes!$A$5:$A${4 + len(OBSERVATION_CODES)}", allow_blank=True)
    ws.add_data_validation(key_dv)

    type_col = NOTES_COLUMNS.index("type") + 1
    key_col = NOTES_COLUMNS.index("key") + 1
    first_data_row = example_row_idx + 1
    last_data_row = example_row_idx + n_rows
    type_dv.add(f"{get_column_letter(type_col)}{first_data_row}:{get_column_letter(type_col)}{last_data_row}")
    key_dv.add(f"{get_column_letter(key_col)}{first_data_row}:{get_column_letter(key_col)}{last_data_row}")

    if test_rows:
        for offset, row_data in enumerate(test_rows):
            r = first_data_row + offset
            for col_idx, col_name in enumerate(NOTES_COLUMNS, start=1):
                ws.cell(row=r, column=col_idx, value=row_data.get(col_name, ""))

    ws.freeze_panes = "A6"
    _autosize(ws, [12, 12, 10, 10, 16, 10, 10, 26, 40])
    return ws


def build_procedures_sheet(wb, n_rows: int = 100, test_rows: list | None = None):
    """Build the Logger Procedures tab: one row per attach/removal/readjustment
    event for a specific logger. See PROCEDURE_TYPES/PROCEDURES_COLUMNS comment
    for why this doesn't mirror an existing Notion DB 1:1.

    Row 4 = header, row 5 = greyed-out example row, row 6+ = entry rows.
    """
    ws = wb.create_sheet("Logger Procedures")
    ws["A1"] = "Logger Procedures (attach / remove / readjust)"
    ws["A1"].font = Font(bold=True, size=14)
    ws["A2"] = (
        "One row per attach/removal/readjustment event for one logger. "
        "procedure_type must be one of: " + ", ".join(PROCEDURE_TYPES) + ". "
        "Fill organism_id and logger_id to match the Deployment tab."
    )
    ws["A2"].font = Font(italic=True, size=10)

    header_row = 4
    for col_idx, col_name in enumerate(PROCEDURES_COLUMNS, start=1):
        cell = ws.cell(row=header_row, column=col_idx, value=col_name)
        cell.font = HEADER_FONT
        cell.fill = HEADER_FILL

    example_row_idx = header_row + 1
    for col_idx, val in enumerate(PROCEDURES_EXAMPLE_ROW, start=1):
        cell = ws.cell(row=example_row_idx, column=col_idx, value=val)
        cell.font = Font(italic=True, color="808080")

    logger_id_dv = DataValidation(
        type="list", formula1=f'"{",".join(lg["Logger ID"] for lg in LOGGERS)}"',
        allow_blank=True, showErrorMessage=False,
    )
    ws.add_data_validation(logger_id_dv)
    type_dv = DataValidation(
        type="list", formula1=f'"{",".join(PROCEDURE_TYPES)}"', allow_blank=True,
    )
    ws.add_data_validation(type_dv)

    logger_id_col = PROCEDURES_COLUMNS.index("logger_id") + 1
    type_col = PROCEDURES_COLUMNS.index("procedure_type") + 1
    first_data_row = example_row_idx + 1
    last_data_row = example_row_idx + n_rows
    logger_id_dv.add(
        f"{get_column_letter(logger_id_col)}{first_data_row}:{get_column_letter(logger_id_col)}{last_data_row}"
    )
    type_dv.add(
        f"{get_column_letter(type_col)}{first_data_row}:{get_column_letter(type_col)}{last_data_row}"
    )

    if test_rows:
        for offset, row_data in enumerate(test_rows):
            r = first_data_row + offset
            for col_idx, col_name in enumerate(PROCEDURES_COLUMNS, start=1):
                ws.cell(row=r, column=col_idx, value=row_data.get(col_name, ""))

    ws.freeze_panes = "A6"
    _autosize(ws, [12, 10, 18, 12, 10, 50])
    return ws


def build_codes_sheet(wb):
    ws = wb.create_sheet("Codes")
    ws["A1"] = "Reference: observation codes, loggers, and conventions"
    ws["A1"].font = Font(bold=True, size=14)

    ws["A3"] = "Observation type codes (use in Observations!key)"
    ws["A3"].font = SECTION_FONT
    header_row = 4
    ws.cell(row=header_row, column=1, value="key").font = HEADER_FONT
    ws.cell(row=header_row, column=1).fill = HEADER_FILL
    ws.cell(row=header_row, column=2, value="description").font = HEADER_FONT
    ws.cell(row=header_row, column=2).fill = HEADER_FILL
    row = header_row + 1
    for key, desc in OBSERVATION_CODES:
        ws.cell(row=row, column=1, value=key)
        ws.cell(row=row, column=2, value=desc)
        row += 1

    row += 2
    ws.cell(row=row, column=1, value="type (use in Observations!type)").font = SECTION_FONT
    row += 1
    for type_key, desc in [
        ("point", "Instantaneous moment — duration is 0 (e.g. release, blood_draw, dive_start)."),
        ("event", "Has a meaningful duration in seconds (e.g. restraint, logger_on_animal, surface_interval)."),
        ("state", "Reserved for pipeline-generated states; do not use by hand in the field."),
    ]:
        ws.cell(row=row, column=1, value=type_key)
        ws.cell(row=row, column=2, value=desc)
        row += 1

    row += 2
    ws.cell(row=row, column=1, value="procedure_type (use in Logger Procedures!procedure_type)").font = SECTION_FONT
    row += 1
    for type_key, desc in [
        ("attachment", "Logger attached to the animal (matches Notion Procedure DB's 'attachment' type)."),
        ("removal", "Logger removed from the animal (matches Notion Procedure DB's 'removal' type)."),
        ("instrument-adjustment", "Logger repositioned/re-secured without full removal (matches Notion Procedure DB's 'instrument-adjustment' type)."),
    ]:
        ws.cell(row=row, column=1, value=type_key)
        ws.cell(row=row, column=2, value=desc)
        row += 1

    row += 2
    ws.cell(row=row, column=1, value="Loggers in scope this season").font = SECTION_FONT
    row += 1
    ws.cell(row=row, column=1, value="Logger ID").font = HEADER_FONT
    ws.cell(row=row, column=1).fill = HEADER_FILL
    ws.cell(row=row, column=2, value="Manufacturer").font = HEADER_FONT
    ws.cell(row=row, column=2).fill = HEADER_FILL
    ws.cell(row=row, column=3, value="Montage ID").font = HEADER_FONT
    ws.cell(row=row, column=3).fill = HEADER_FILL
    row += 1
    for logger in LOGGERS:
        ws.cell(row=row, column=1, value=logger["Logger ID"])
        ws.cell(row=row, column=2, value=logger["Manufacturer"])
        ws.cell(row=row, column=3, value=logger["Montage ID"])
        row += 1

    row += 2
    ws.cell(row=row, column=1, value="Notes").font = SECTION_FONT
    row += 1
    for note in [
        f"Locality/time zone are fixed for this season: {LOCALITY} / {TIME_ZONE}.",
        "Blood Sampler (BS-01) has no digital file format yet — pick it from the Manual (Blood Sampler) row's dropdown and note anything relevant in Deployment notes; no start/stop time or filename stem is meaningful for it.",
        "If a 2nd unit of the same manufacturer was used at once (e.g. two Little Leonardo tags), use that family's ‘which used? (2nd unit)’ row (its own dropdown + start/stop/filename-stem) instead of writing both IDs into one cell — Excel dropdowns can't hold more than one value per cell.",
        "This workbook is an offline capture tool, not a Notion write path. Transcribe into Notion (Deployment/Recording/Logger/Observation DBs) and into each deployment's 01_raw-data/<deployment>_00_Notes.xlsx once back online.",
        "Times should be in 24h local time (Antarctica/McMurdo) unless noted otherwise in Deployment notes.",
        "Organism ID: real birds use the Notion-formal species-code + number id (e.g. apfo-001). Test/simulated columns use an id that can never collide with a real one (e.g. apfo-test1) and are NEVER written back to Notion — they exist only to run pyologger offline against fake data.",
        "Logger Procedures tab: Notion's Procedure DB has a Procedure Type field with these exact values (attachment/removal/instrument-adjustment) but no Logger ID column, and the separate Attachment DB has no datetime fields — so there's no existing Notion place for a per-logger timestamped attach/remove/readjust log yet. Fill in this tab in the field; transcription into Notion once back online may require adding a Logger ID relation to Procedure DB first.",
    ]:
        ws.cell(row=row, column=1, value=note)
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=4)
        ws.cell(row=row, column=1).alignment = Alignment(wrap_text=True)
        row += 1

    _autosize(ws, [20, 60, 20, 14])
    return ws


# Test data for "apfo-test1" -- the 2026-11-14 simulated deployment at
# /Volumes/WORK-SSD/Datasets/Unpublished/simulation_JKB/2026-10-09_apfo-test/
# 2026-11-14_apfo-001_SIM. Real timestamps pulled from that deployment's own
# raw files (Notes.xlsx, MN-05 EDF header, LL-04/05 TXT headers, iSTAT CSV),
# not invented, so a pyologger run against this test row exercises genuine
# multi-logger timing (loggers starting seconds apart, etc.). Organism ID is
# "apfo-test1", not the sim's real "apfo-001", so this row can never be
# confused with real Notion data and is NEVER written back to Notion -- it
# exists only to test-run pyologger offline.
APFO_TEST1_DEPLOYMENT = {
    "Organism ID": "apfo-test1",
    "Project ID": "SimTest1",
    "Date (YYYY-MM-DD)": "2026-11-14",
    "Recorder initials": "SIM",
    "Capture time": "2026-11-14 08:32:00",
    "Release time": "2026-11-14 09:00:00",
    "Mass (kg)": "",  # not recorded anywhere in the simulation's source data
    "Deployment notes": (
        "SIMULATED TEST DATA, not a real deployment. Loggers attached 08:55, "
        "animal released 09:00, recaptured 09:33:59 on ice edge, loggers "
        "removed 10:00. 3 dives observed. Source: simulation_JKB/"
        "2026-10-09_apfo-test/2026-11-14_apfo-001_SIM."
    ),
    # Manitty: only MN-05 is in this simulation.
    "Manitty — which used?": "MN-05",
    "Manitty — start time": "2026-11-14 09:00:00",
    "Manitty — stop time": "2026-11-14 10:00:00",
    # Little Leonardo: LL-04 AND LL-05 are both used simultaneously in this
    # simulation (3 seconds apart) -- a real example of the 2nd-unit case.
    "Little Leonardo — which used?": "LL-04",
    "Little Leonardo — which used? (2nd unit)": "LL-05",
    "Little Leonardo — start time": "LL-04: 2026-11-14 09:00:12; LL-05: 2026-11-14 09:00:15",
    "Little Leonardo — stop time": "2026-11-14 10:00:00 (both)",
    # Abbott (iSTAT): one draw+analysis run pre-deployment, one post.
    "Abbott — which used?": "IS-01",
    "Abbott — start time": "2026-11-14 08:49:10",
    "Abbott — stop time": "2026-11-14 09:41:49",
    # Not present in this simulation -- left as None rather than guessed.
    "CATS — which used?": "None",
    "Manual (Blood Sampler) — which used?": "None",
}

# Observation rows for apfo-test1, transcribed from the simulation's own
# Notes.xlsx (restraint/blood_draw/logger_on_animal/release/dive_manual/
# recapture) plus the iSTAT run timestamps, using "apfo-test1" as organism_id
# instead of the sim's real "apfo-001" for the same never-write-to-Notion reason.
APFO_TEST1_OBSERVATIONS = [
    {"organism_id": "apfo-test1", "date": "2026-11-14", "time": "08:32:00", "type": "event",
     "key": "restraint", "value": "", "duration": "1680",
     "short_description": "animal restrained",
     "long_description": "Animal captured and restrained for instrumentation and blood sampling"},
    {"organism_id": "apfo-test1", "date": "2026-11-14", "time": "08:46:00", "type": "point",
     "key": "blood_draw", "value": "", "duration": "0",
     "short_description": "pre-deployment blood draw",
     "long_description": "Pre-deployment draw for iSTAT (CG4+ and CG8+); site/vein not recorded in SIM"},
    {"organism_id": "apfo-test1", "date": "2026-11-14", "time": "08:55:00", "type": "event",
     "key": "logger_on_animal", "value": "", "duration": "3900",
     "short_description": "loggers on animal",
     "long_description": "MN-05, LL-04, LL-05 attached 08:55; removed 10:00"},
    {"organism_id": "apfo-test1", "date": "2026-11-14", "time": "09:00:00", "type": "point",
     "key": "release", "value": "", "duration": "0",
     "short_description": "animal released", "long_description": "Released to water"},
    {"organism_id": "apfo-test1", "date": "2026-11-14", "time": "09:02:07", "type": "point",
     "key": "dive_manual", "value": "40.9", "duration": "542",
     "short_description": "dive 1", "long_description": "Observed dive, max depth 40.9 m, duration 542 s"},
    {"organism_id": "apfo-test1", "date": "2026-11-14", "time": "09:16:53", "type": "point",
     "key": "dive_manual", "value": "31.8", "duration": "114",
     "short_description": "dive 2", "long_description": "Observed dive, max depth 31.8 m, duration 114 s"},
    {"organism_id": "apfo-test1", "date": "2026-11-14", "time": "09:21:51", "type": "point",
     "key": "dive_manual", "value": "52.5", "duration": "672",
     "short_description": "dive 3", "long_description": "Observed dive, max depth 52.5 m, duration 672 s"},
    {"organism_id": "apfo-test1", "date": "2026-11-14", "time": "09:33:59", "type": "point",
     "key": "recapture", "value": "", "duration": "0",
     "short_description": "animal recaptured", "long_description": "Recaptured on ice edge"},
    {"organism_id": "apfo-test1", "date": "2026-11-14", "time": "09:37:59", "type": "point",
     "key": "blood_draw", "value": "", "duration": "0",
     "short_description": "post-deployment blood draw",
     "long_description": "Post-deployment draw for iSTAT (CG4+ and CG8+); site/vein not recorded in SIM"},
]

# Logger Procedures test rows for apfo-test1. The simulation's own Notes.xlsx
# only records one combined "logger_on_animal" event (08:55-10:00) covering
# MN-05/LL-04/LL-05 together -- it has no per-logger attach timestamp and no
# readjustment/removal events at all, so there is exactly one real attachment
# procedure per logger to transcribe, and nothing to invent for removal/
# instrument-adjustment rows (left out rather than guessed).
APFO_TEST1_PROCEDURES = [
    {"organism_id": "apfo-test1", "logger_id": "MN-05", "procedure_type": "attachment",
     "date": "2026-11-14", "time": "08:55:00",
     "notes": "Attached with LL-04/LL-05 at 08:55 per sim Notes.xlsx logger_on_animal event; no per-logger breakdown in source data"},
    {"organism_id": "apfo-test1", "logger_id": "LL-04", "procedure_type": "attachment",
     "date": "2026-11-14", "time": "08:55:00",
     "notes": "Attached with MN-05/LL-05 at 08:55 per sim Notes.xlsx logger_on_animal event; no per-logger breakdown in source data"},
    {"organism_id": "apfo-test1", "logger_id": "LL-05", "procedure_type": "attachment",
     "date": "2026-11-14", "time": "08:55:00",
     "notes": "Attached with MN-05/LL-04 at 08:55 per sim Notes.xlsx logger_on_animal event; no per-logger breakdown in source data"},
]


def main():
    parser = argparse.ArgumentParser(description="Build the offline field metadata template")
    parser.add_argument("--out", default=DEFAULT_OUT)
    parser.add_argument("--n-individuals", type=int, default=8)
    parser.add_argument(
        "--with-test-data", action="store_true",
        help="Pre-populate Individual 1 with apfo-test1 simulated-deployment data for a pyologger test run.",
    )
    args = parser.parse_args()

    test_columns = {0: APFO_TEST1_DEPLOYMENT} if args.with_test_data else None
    test_obs_rows = APFO_TEST1_OBSERVATIONS if args.with_test_data else None
    test_proc_rows = APFO_TEST1_PROCEDURES if args.with_test_data else None

    wb = Workbook()
    build_deployment_sheet(wb, args.n_individuals, test_columns=test_columns)
    build_observations_sheet(wb, test_rows=test_obs_rows)
    build_procedures_sheet(wb, test_rows=test_proc_rows)
    build_codes_sheet(wb)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    wb.save(args.out)
    print(f"✅ Wrote template: {args.out}")


if __name__ == "__main__":
    main()
