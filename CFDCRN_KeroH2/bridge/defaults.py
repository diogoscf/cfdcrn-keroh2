from __future__ import annotations

TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Final

    from CFDCRN_KeroH2.bridge.cfd_to_crn import LayoutFromCFD_Kwargs
    from CFDCRN_KeroH2.CFD.data_intake import AvailableCFDModels


DEFAULT_LAYOUT_PARAMS_RANS_HPS10: Final[LayoutFromCFD_Kwargs] = {
    "inlet_idxs": {"gas": "region_1a"},
    "inj_spray_idxs": {"kero_liquid": "region_1a"},  # not usually relevant except for HPS sweeps
    "outlet_idx": "region_27",
    "single_flow_pairs": {
        ("region_17", "region_20"),
        ("region_18", "region_20"),
        ("region_20", "region_23"),
    },
    "no_flow_pairs": {
        ("region_15", "region_20"),  # not actually connected
        ("region_23", "region_24"),  # no flow between adjacent PFRs
        ("region_24", "region_25"),  # no flow between adjacent PFRs
    },
    "pfrs": ("region_23", "region_24", "region_25", "region_27"),
}

DEFAULT_LAYOUT_PARAMS_RANS_HPS00: Final[LayoutFromCFD_Kwargs] = {
    "inlet_idxs": {"gas": "region_1"},
    "inj_spray_idxs": {"kero_liquid": "region_2"},
    "outlet_idx": "region_28",
    "force_spray_reactors": {"region_6da", "region_6db", "region_7eb", "region_17aa", "region_17bb"},
    "force_non_spray_reactors": {"region_1"},  # region 1 (idx 0) should be non-spray
    "single_flow_pairs": {
        ("region_23b", "region_26"),
        ("region_24", "region_26"),
        ("region_23b", "region_25"),
        ("region_22b", "region_26"),
    },
    "no_flow_pairs": {("region_25", "region_26")},
    "pfrs": ("region_25", "region_26", "region_28"),
}

DEFAULT_LAYOUT_PARAMS_RANS_HPS00_CI: Final[LayoutFromCFD_Kwargs] = DEFAULT_LAYOUT_PARAMS_RANS_HPS00 | {
    "recombine_clusters": {"region_02": ("region_00", "region_2")},
    "inlet_idxs": {"gas": "region_00"},
}

DEFAULT_LAYOUT_PARAMS_SBES_HPS00: Final[LayoutFromCFD_Kwargs] = {
    "inlet_idxs": {"gas": "region_1"},
    "inj_spray_idxs": {"kero_liquid": "region_2"},
    "outlet_idx": "region_44",
    "single_flow_pairs": {
        ("region_29", "region_35"),
        ("region_30", "region_36"),
        ("region_30", "region_37"),
        ("region_36", "region_40"),
        ("region_37", "region_41"),
        ("region_41", "region_43"),
    },
    "no_flow_pairs": {
        ("region_29", "region_36"),  # not actually connected
        ("region_37", "region_42"),  # not actually connected
        ("region_39", "region_40"),  # no flow between adjacent PFRs
        ("region_40", "region_41"),  # no flow between adjacent PFRs
        ("region_41", "region_42"),  # no flow between adjacent PFRs
    },
    "pfrs": ("region_39", "region_40", "region_41", "region_42", "region_44"),
}

DEFAULT_LAYOUT_PARAMS_SBES_HPS06: Final[LayoutFromCFD_Kwargs] = {
    "inlet_idxs": {"gas": "region_1"},
    "inj_spray_idxs": {"kero_liquid": "region_2"},
    "outlet_idx": "region_48",
    "single_flow_pairs": {
        ("region_35", "region_41"),
        ("region_35", "region_42"),
        ("region_37", "region_41"),
        ("region_38", "region_40"),
        ("region_38", "region_41"),
        ("region_40", "region_43"),
        ("region_40", "region_44"),
        ("region_40", "region_45"),
        ("region_41", "region_44"),
        ("region_41", "region_45"),
        ("region_41", "region_46"),
        ("region_42", "region_45"),
        ("region_42", "region_46"),
    },
    "no_flow_pairs": {
        ("region_43", "region_44"),  # no flow between adjacent PFRs
        ("region_44", "region_45"),  # no flow between adjacent PFRs
        ("region_45", "region_46"),  # no flow between adjacent PFRs
    },
    "pfrs": ("region_43", "region_44", "region_45", "region_46", "region_48"),
}

DEFAULT_LAYOUT_PARAMS_SBES_HPS10: Final[LayoutFromCFD_Kwargs] = {
    "inlet_idxs": {"gas": "region_1"},
    "inj_spray_idxs": {"kero_liquid": "region_1"},  # not usually relevant except for HPS sweeps
    "outlet_idx": "region_35",
    "single_flow_pairs": {
        ("region_25", "region_29"),
        ("region_26", "region_29"),
        ("region_26", "region_30"),
        ("region_28", "region_31"),
        ("region_29", "region_32"),
        ("region_29", "region_33"),
        ("region_30", "region_32"),
        ("region_30", "region_33"),
    },
    "no_flow_pairs": {
        ("region_31", "region_32"),  # no flow between adjacent PFRs
        ("region_32", "region_33"),  # no flow between adjacent PFRs
    },
    "pfrs": ("region_31", "region_32", "region_33", "region_35"),
}

DEFAULT_LAYOUTS_PARAMS: Final[dict[AvailableCFDModels, dict[str, LayoutFromCFD_Kwargs]]] = {
    "RANS": {
        "0.00": DEFAULT_LAYOUT_PARAMS_RANS_HPS00,
        "0.00_CI": DEFAULT_LAYOUT_PARAMS_RANS_HPS00_CI,  # combined inlets
        "1.00": DEFAULT_LAYOUT_PARAMS_RANS_HPS10,
    },
    "SBES": {
        "0.00": DEFAULT_LAYOUT_PARAMS_SBES_HPS00,
        "0.60": DEFAULT_LAYOUT_PARAMS_SBES_HPS06,
        "1.00": DEFAULT_LAYOUT_PARAMS_SBES_HPS10,
    },
}
