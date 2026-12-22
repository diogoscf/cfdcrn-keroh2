"""Some useful known data about the reactors for postprocessing"""

# this is mostly to exclude reactors from the analysis
# this means that some reactors that may be part of recirculation zons
# but also represent the main path are not included in the below list
recirc_reactors: dict[str, dict[str, tuple[str, ...]]] = {
    "RANS": {
        "0.00": (
            # "region_8a",  # kinda recirculation but for the purposes of only looking at main path, should not exclude
            # "region_8b",  # kinda recirculation but for the purposes of only looking at main path, should not exclude
            "region_8c",
            "region_8d",
            "region_9",
            "region_10",
            "region_11",
            "region_12",
            "region_13",
            "region_14",
            "region_18",
            "region_19",
            "region_20",
            "region_21",
            "region_24",  # could be considered main path but also sort of exit from recirc so exclude
        ),
        "1.00": (
            "region_3",  # region 2 also recirc but defo part of main path too so include
            "region_4",
            "region_13",
            "region_14",
            "region_15",
            "region_16a",
            "region_16b",
            "region_17",
        ),
    },
    "SBES": {
        "0.00": (
            "region_18",
            "region_19",
            "region_20",
            "region_21",
            "region_22",
            "region_23",
            "region_24a",
            # "region_24b",  # kinda recirc but also kinda main path so include
            "region_25a",
            # "region_25b",  # kinda recirc but also kinda main path so include
            "region_28",
            "region_29",
        ),
        "0.60": (
            "region_18",
            "region_19",
            "region_20",
            "region_21",
            "region_22",
            "region_31",
            "region_32",
            "region_33",
            "region_34",
            "region_35",
        ),
        "1.00": (
            "region_13a",
            "region_13b",
            "region_14",
            "region_15",
            "region_16",
            "region_17",
            "region_21",
            "region_22",
            "region_23a",
            "region_23b",
            "region_26",
            "region_27",
        ),
    },
}
