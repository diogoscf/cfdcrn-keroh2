from pathlib import Path

from CFDCRN_KeroH2.bridge.util import crn_layout_name

TYPE_CHECKING = False
if TYPE_CHECKING:
    from typing import Final

    from CFDCRN_KeroH2.bridge.cfd_to_crn import RecombineClustersType

# default N clusters is 70
clusters_rans_00: dict[int, RecombineClustersType] = {
    41: {
        "region_45": ("region_4a", "region_4b", "region_5a", "region_5b", "region_4c", "region_5c"),  # mod (-1)
        "region_7(abc)a": ("region_7aa", "region_7ba", "region_7ca"),
        "region_7(abc)b+": ("region_7ab", "region_7bb", "region_7cb", "region_7cc", "region_7cd"),  # mod (-1)
        "region_7de": ("region_7da", "region_7db", "region_7dc", "region_7ea", "region_7eb"),  # mod (-1)
        "region_17(ab)": ("region_17aa", "region_17ab", "region_17ba", "region_17bb"),
        "region_6(bcd)": (  # mod (-1)
            "region_6ba",
            "region_6bb",
            "region_6bc",
            "region_6bd",
            "region_6ca",
            "region_6cc",
            "region_6ce",
            "region_6cb",
            "region_6cd",
            "region_6cf",
            "region_6da",
            "region_6db",
        ),
    },
    45: {
        "region_45ab": ("region_4a", "region_4b", "region_5a", "region_5b"),  # mod (-1)
        "region_45c": ("region_4c", "region_5c"),  # new
        "region_7(abc)a": ("region_7aa", "region_7ba", "region_7ca"),  # mod (-1)
        "region_7(ab)b": ("region_7ab", "region_7bb"),
        "region_7c(bcd)": ("region_7cb", "region_7cc", "region_7cd"),
        "region_7d": ("region_7da", "region_7db", "region_7dc"),
        "region_7e": ("region_7ea", "region_7eb"),
        "region_17(ab)": ("region_17aa", "region_17ab", "region_17ba", "region_17bb"),  # mod (-1)
        "region_6b": ("region_6ba", "region_6bb", "region_6bc", "region_6bd"),
        "region_6(cd)": (  # mod (-1)
            "region_6ca",
            "region_6cc",
            "region_6ce",
            "region_6cb",
            "region_6cd",
            "region_6cf",
            "region_6da",
            "region_6db",
        ),
    },
    50: {
        "region_45a": ("region_4a", "region_5a"),
        "region_45b": ("region_4b", "region_5b"),  # new
        "region_7(ab)a": ("region_7aa", "region_7ba"),  # new
        "region_7(ab)b": ("region_7ab", "region_7bb"),  # new
        "region_7c(bcd)": ("region_7cb", "region_7cc", "region_7cd"),  # mod (-1)
        "region_7d": ("region_7da", "region_7db", "region_7dc"),
        "region_7e": ("region_7ea", "region_7eb"),
        "region_6d": ("region_6da", "region_6db"),
        "region_17a": ("region_17aa", "region_17ab"),
        "region_17b": ("region_17ba", "region_17bb"),
        "region_6b": ("region_6ba", "region_6bb", "region_6bc", "region_6bd"),
        "region_6c": ("region_6ca", "region_6cc", "region_6ce", "region_6cb", "region_6cd", "region_6cf"),  # mod (-1)
    },
    55: {
        "region_45a": ("region_4a", "region_5a"),  # new
        "region_7c(bc)": ("region_7cb", "region_7cc"),  # new
        "region_7d": ("region_7da", "region_7db", "region_7dc"),  # mod (-1)
        "region_7e": ("region_7ea", "region_7eb"),
        "region_6d": ("region_6da", "region_6db"),
        "region_17a": ("region_17aa", "region_17ab"),
        "region_17b": ("region_17ba", "region_17bb"),
        "region_6b": ("region_6ba", "region_6bb", "region_6bc", "region_6bd"),  # mod (-1)
        "region_6c(ace)": ("region_6ca", "region_6cc", "region_6ce"),  # mod (-1 together with below)
        "region_6c(bdf)": ("region_6cb", "region_6cd", "region_6cf"),  # mod (-1 together with above)
    },
    60: {
        "region_7d(bc)": ("region_7db", "region_7dc"),
        "region_7e": ("region_7ea", "region_7eb"),
        "region_6d": ("region_6da", "region_6db"),
        "region_17a": ("region_17aa", "region_17ab"),
        "region_17b": ("region_17ba", "region_17bb"),  # new
        "region_6b(ac)": ("region_6ba", "region_6bc"),  # new
        "region_6b(bd)": ("region_6bb", "region_6bd"),  # new
        "region_6c(ac)": ("region_6ca", "region_6cc"),  # new
        "region_6c(bd)": ("region_6cb", "region_6cd"),  # new
        "region_6c(ef)": ("region_6ce", "region_6cf"),
    },
    65: {
        "region_7d(bc)": ("region_7db", "region_7dc"),  # new
        "region_7e": ("region_7ea", "region_7eb"),
        "region_6d": ("region_6da", "region_6db"),
        "region_17a": ("region_17aa", "region_17ab"),
        "region_6c(ef)": ("region_6ce", "region_6cf"),
    },
    66: {
        "region_7e": ("region_7ea", "region_7eb"),  # new
        "region_6d": ("region_6da", "region_6db"),
        "region_17a": ("region_17aa", "region_17ab"),
        "region_6c(ef)": ("region_6ce", "region_6cf"),
    },
    67: {
        "region_6d": ("region_6da", "region_6db"),
        "region_17a": ("region_17aa", "region_17ab"),  # new
        "region_6c(ef)": ("region_6ce", "region_6cf"),
    },
    68: {
        "region_6d": ("region_6da", "region_6db"),
        "region_6c(ef)": ("region_6ce", "region_6cf"),  # new
    },
    69: {"region_6d": ("region_6da", "region_6db")},
    70: {},  # by default, no recombine
}

clusters_sbes_00: dict[int, RecombineClustersType] = {
    45: {
        "region_6": ("region_6a", "region_6b", "region_6c", "region_6d"),
        "region_7": ("region_7a", "region_7b", "region_7c", "region_7d"),
        "region_8": ("region_8a", "region_8b", "region_8c", "region_8d", "region_8e", "region_8f"),  # comb (-1)
        "region_9": ("region_9a", "region_9b", "region_9c", "region_9d"),
        "region_10": ("region_10a", "region_10b", "region_10c", "region_10d", "region_10e"),
        "region_11": ("region_11a", "region_11b", "region_11c", "region_11d", "region_11e"),  # comb (-1)
        "region_14": ("region_14a", "region_14b", "region_14c", "region_14d"),
        "region_15": ("region_15a", "region_15b", "region_15c", "region_15d"),  # comb (-1)
        "region_17": ("region_17a", "region_17b", "region_17c"),
        "region_24": ("region_24a", "region_24b"),
        "region_25": ("region_25a", "region_25b"),  # new
        "region_27": ("region_27a", "region_27b"),
        "region_32": ("region_32a", "region_32b"),  # new
    },
    50: {
        "region_6": ("region_6a", "region_6b", "region_6c", "region_6d"),  # comb (-1)
        "region_7": ("region_7a", "region_7b", "region_7c", "region_7d"),  # comb (-1)
        "region_8(abcd)": ("region_8a", "region_8b", "region_8c", "region_8d"),
        "region_8(ef)": ("region_8e", "region_8f"),
        "region_9": ("region_9a", "region_9b", "region_9c", "region_9d"),  # comb (-1)
        "region_10": ("region_10a", "region_10b", "region_10c", "region_10d", "region_10e"),  # comb (-1)
        "region_11(abc)": ("region_11a", "region_11b", "region_11c"),
        "region_11(de)": ("region_11d", "region_11e"),
        "region_14": ("region_14a", "region_14b", "region_14c", "region_14d"),  # comb (-1)
        "region_15(ab)": ("region_15a", "region_15b"),
        "region_15(cd)": ("region_15c", "region_15d"),
        "region_17": ("region_17a", "region_17b", "region_17c"),
        "region_24": ("region_24a", "region_24b"),
        "region_27": ("region_27a", "region_27b"),
    },
    55: {
        "region_6(ab)": ("region_6a", "region_6b"),
        "region_6(cd)": ("region_6c", "region_6d"),
        "region_7(ab)": ("region_7a", "region_7b"),
        "region_7(cd)": ("region_7c", "region_7d"),
        "region_8(abcd)": ("region_8a", "region_8b", "region_8c", "region_8d"),  # comb (-1)
        "region_8(ef)": ("region_8e", "region_8f"),
        "region_9(ab)": ("region_9a", "region_9b"),
        "region_9(cd)": ("region_9c", "region_9d"),
        "region_10(ab)": ("region_10a", "region_10b"),
        "region_10(cde)": ("region_10c", "region_10d", "region_10e"),
        "region_11(abc)": ("region_11a", "region_11b", "region_11c"),  # mod (-1)
        "region_11(de)": ("region_11d", "region_11e"),
        "region_14(ab)": ("region_14a", "region_14b"),  # new
        "region_14(cd)": ("region_14c", "region_14d"),
        "region_15(ab)": ("region_15a", "region_15b"),  # new
        "region_15(cd)": ("region_15c", "region_15d"),
        "region_17": ("region_17a", "region_17b", "region_17c"),  # mod (-1)
        "region_24": ("region_24a", "region_24b"),
        "region_27": ("region_27a", "region_27b"),
    },
    60: {
        "region_6(ab)": ("region_6a", "region_6b"),  # new
        "region_6(cd)": ("region_6c", "region_6d"),
        "region_7(ab)": ("region_7a", "region_7b"),  # new
        "region_7(cd)": ("region_7c", "region_7d"),
        "region_8(ab)": ("region_8a", "region_8b"),  # new
        "region_8(cd)": ("region_8c", "region_8d"),
        "region_8(ef)": ("region_8e", "region_8f"),
        "region_9(ab)": ("region_9a", "region_9b"),
        "region_9(cd)": ("region_9c", "region_9d"),
        "region_10(ab)": ("region_10a", "region_10b"),
        "region_10(cde)": ("region_10c", "region_10d", "region_10e"),  # mod (-1)
        "region_11(ab)": ("region_11a", "region_11b"),
        "region_11(de)": ("region_11d", "region_11e"),
        "region_14(cd)": ("region_14c", "region_14d"),
        "region_15(cd)": ("region_15c", "region_15d"),
        "region_17(ab)": ("region_17a", "region_17b"),
        "region_24": ("region_24a", "region_24b"),  # new
        "region_27": ("region_27a", "region_27b"),
    },
    65: {
        "region_6(cd)": ("region_6c", "region_6d"),  # new
        "region_7(cd)": ("region_7c", "region_7d"),  # new
        "region_8(cd)": ("region_8c", "region_8d"),
        "region_8(ef)": ("region_8e", "region_8f"),  # new
        "region_9(ab)": ("region_9a", "region_9b"),
        "region_9(cd)": ("region_9c", "region_9d"),
        "region_10(ab)": ("region_10a", "region_10b"),
        "region_10(cd)": ("region_10c", "region_10d"),
        "region_11(ab)": ("region_11a", "region_11b"),
        "region_11(de)": ("region_11d", "region_11e"),  # new
        "region_14(cd)": ("region_14c", "region_14d"),  # new
        "region_17(ab)": ("region_17a", "region_17b"),
        "region_27": ("region_27a", "region_27b"),
    },
    70: {
        "region_8(cd)": ("region_8c", "region_8d"),  # new
        "region_9(ab)": ("region_9a", "region_9b"),
        "region_9(cd)": ("region_9c", "region_9d"),
        "region_10(ab)": ("region_10a", "region_10b"),
        "region_10(cd)": ("region_10c", "region_10d"),
        "region_11(ab)": ("region_11a", "region_11b"),
        "region_17(ab)": ("region_17a", "region_17b"),  # new
        "region_27": ("region_27a", "region_27b"),
    },
    72: {
        "region_9(ab)": ("region_9a", "region_9b"),  # new
        "region_9(cd)": ("region_9c", "region_9d"),
        "region_10(ab)": ("region_10a", "region_10b"),  # new
        "region_10(cd)": ("region_10c", "region_10d"),
        "region_11(ab)": ("region_11a", "region_11b"),
        "region_27": ("region_27a", "region_27b"),
    },
    74: {
        "region_9(cd)": ("region_9c", "region_9d"),
        "region_10(cd)": ("region_10c", "region_10d"),
        "region_11(ab)": ("region_11a", "region_11b"),  # new
        "region_27": ("region_27a", "region_27b"),
    },
    75: {
        "region_9(cd)": ("region_9c", "region_9d"),
        "region_10(cd)": ("region_10c", "region_10d"),
        "region_27": ("region_27a", "region_27b"),  # new
    },
    76: {
        "region_9(cd)": ("region_9c", "region_9d"),
        "region_10(cd)": ("region_10c", "region_10d"),  # new
    },
    77: {"region_9(cd)": ("region_9c", "region_9d")},  # new
    78: {},  # default, no recombine
}

clusters_sbes_06: dict[int, RecombineClustersType] = {
    51: {
        "region_6(ab)/10a": ("region_6a", "region_6b", "region_10a"),  # mod (-1)
        "region_6(cde)": ("region_6c", "region_6d", "region_6e"),
        "region_(7/8)(ab)": ("region_7a", "region_8a", "region_7b", "region_8b"),
        "region_(7/8)(cde)": (
            "region_7c",
            "region_7d",
            "region_8c",
            "region_8d",
            "region_7e",
            "region_8e",
        ),
        "region_9": ("region_9a", "region_9b", "region_9c"),
        "region_10(bcd)/11(ab)": ("region_10b", "region_10c", "region_10d", "region_11a", "region_11b"),  # comb (-1)
        "region_11(cd)": ("region_11c", "region_11d"),
        "region_12": ("region_12a", "region_12b"),
        "region_(13/14/15)(ab)": (  # comb (-1)
            "region_13a",
            "region_13b",
            "region_14a",
            "region_14b",
            "region_15a",
            "region_15b",
        ),
        "region_(13/14/15)c": ("region_13c", "region_14c", "region_15c"),
        "region_(14/15)d": ("region_14d", "region_15d"),
        "region_16(ab)": ("region_16a", "region_16b"),
        "region_17": ("region_17a", "region_17b", "region_17c", "region_17d"),
        "region_23": ("region_23a", "region_23b", "region_23c"),  # mod (-1)
    },
    55: {
        "region_6(ab)": ("region_6a", "region_6b"),  # new
        "region_6(cde)": ("region_6c", "region_6d", "region_6e"),  # mod (-1)
        "region_(7/8)(ab)": ("region_7a", "region_8a", "region_7b", "region_8b"),  # comb (-1)
        "region_(7/8)(cde)": (  # comb (-1)
            "region_7c",
            "region_7d",
            "region_8c",
            "region_8d",
            "region_7e",
            "region_8e",
        ),
        "region_9": ("region_9a", "region_9b", "region_9c"),
        "region_10(bcd)": ("region_10b", "region_10c", "region_10d"),
        "region_11(ab)": ("region_11a", "region_11b"),
        "region_11(cd)": ("region_11c", "region_11d"),
        "region_12": ("region_12a", "region_12b"),
        "region_(13/14)(ab)": ("region_13a", "region_13b", "region_14a", "region_14b"),
        "region_(13/14/15)c": ("region_13c", "region_14c", "region_15c"),  # mod (-1)
        "region_(14/15)d": ("region_14d", "region_15d"),
        "region_15(ab)": ("region_15a", "region_15b"),
        "region_16(ab)": ("region_16a", "region_16b"),
        "region_17": ("region_17a", "region_17b", "region_17c", "region_17d"),
        "region_23(ab)": ("region_23a", "region_23b"),
    },
    60: {
        "region_6(cd)": ("region_6c", "region_6d"),
        "region_(7/8)(cd)": ("region_7c", "region_7d", "region_8c", "region_8d"),  # comb (-1)
        "region_(7/8)a": ("region_7a", "region_8a"),
        "region_(7/8)b": ("region_7b", "region_8b"),
        "region_(7/8)e": ("region_7e", "region_8e"),  # new
        "region_9": ("region_9a", "region_9b", "region_9c"),
        "region_10(bcd)": ("region_10b", "region_10c", "region_10d"),  # mod (-1)
        "region_11(ab)": ("region_11a", "region_11b"),
        "region_11(cd)": ("region_11c", "region_11d"),
        "region_12": ("region_12a", "region_12b"),
        "region_(13/14)(ab)": ("region_13a", "region_13b", "region_14a", "region_14b"),  # comb (-1)
        "region_(13/14)c": ("region_13c", "region_14c"),
        "region_(14/15)d": ("region_14d", "region_15d"),
        "region_15(ab)": ("region_15a", "region_15b"),
        "region_16(ab)": ("region_16a", "region_16b"),
        "region_17": ("region_17a", "region_17b", "region_17c", "region_17d"),  # comb (-1)
        "region_23(ab)": ("region_23a", "region_23b"),
    },
    65: {
        "region_6(cd)": ("region_6c", "region_6d"),  # new
        "region_7(cd)": ("region_7c", "region_7d"),  # new
        "region_8(cd)": ("region_8c", "region_8d"),  # new
        "region_(7/8)a": ("region_7a", "region_8a"),
        "region_(7/8)b": ("region_7b", "region_8b"),  # new
        "region_9": ("region_9a", "region_9b", "region_9c"),  # new
        "region_10(bc)": ("region_10b", "region_10c"),
        "region_11(ab)": ("region_11a", "region_11b"),
        "region_11(cd)": ("region_11c", "region_11d"),
        "region_12": ("region_12a", "region_12b"),
        "region_13(ab)": ("region_13a", "region_13b"),
        "region_(13/14)c": ("region_13c", "region_14c"),
        "region_(14/15)d": ("region_14d", "region_15d"),
        "region_14(ab)": ("region_14a", "region_14b"),
        "region_15(ab)": ("region_15a", "region_15b"),
        "region_16(ab)": ("region_16a", "region_16b"),
        "region_17(ab)": ("region_17a", "region_17b"),
        "region_17(cd)": ("region_17c", "region_17d"),
        "region_23(ab)": ("region_23a", "region_23b"),
    },
    70: {
        "region_(7/8)a": ("region_7a", "region_8a"),  # new
        "region_9(ab)": ("region_9a", "region_9b"),  # new
        "region_10(bc)": ("region_10b", "region_10c"),  # new
        "region_11(ab)": ("region_11a", "region_11b"),  # new
        "region_11(cd)": ("region_11c", "region_11d"),
        "region_12": ("region_12a", "region_12b"),
        "region_13(ab)": ("region_13a", "region_13b"),
        "region_(13/14)c": ("region_13c", "region_14c"),  # new
        "region_(14/15)d": ("region_14d", "region_15d"),
        "region_14(ab)": ("region_14a", "region_14b"),
        "region_15(ab)": ("region_15a", "region_15b"),
        "region_16(ab)": ("region_16a", "region_16b"),
        "region_17(ab)": ("region_17a", "region_17b"),
        "region_17(cd)": ("region_17c", "region_17d"),
        "region_23(ab)": ("region_23a", "region_23b"),
    },
    75: {
        "region_11(cd)": ("region_11c", "region_11d"),  # new
        "region_12": ("region_12a", "region_12b"),
        "region_13(ab)": ("region_13a", "region_13b"),  # new
        "region_(14/15)d": ("region_14d", "region_15d"),
        "region_14(ab)": ("region_14a", "region_14b"),  # new
        "region_15(ab)": ("region_15a", "region_15b"),  # new
        "region_16(ab)": ("region_16a", "region_16b"),  # new
        "region_17(ab)": ("region_17a", "region_17b"),
        "region_17(cd)": ("region_17c", "region_17d"),
        "region_23(ab)": ("region_23a", "region_23b"),
    },
    80: {
        "region_12": ("region_12a", "region_12b"),
        "region_(14/15)d": ("region_14d", "region_15d"),
        "region_17(ab)": ("region_17a", "region_17b"),  # new
        "region_17(cd)": ("region_17c", "region_17d"),
        "region_23(ab)": ("region_23a", "region_23b"),
    },
    81: {
        "region_12": ("region_12a", "region_12b"),
        "region_(14/15)d": ("region_14d", "region_15d"),
        "region_17(cd)": ("region_17c", "region_17d"),  # new
        "region_23(ab)": ("region_23a", "region_23b"),
    },
    82: {
        "region_12": ("region_12a", "region_12b"),  # new
        "region_(14/15)d": ("region_14d", "region_15d"),
        "region_23(ab)": ("region_23a", "region_23b"),
    },
    83: {
        "region_(14/15)d": ("region_14d", "region_15d"),  # new
        "region_23(ab)": ("region_23a", "region_23b"),
    },
    84: {"region_23(ab)": ("region_23a", "region_23b")},  # new
    85: {},  # default, no recombine
}

clusters_sbes_10: dict[int, RecombineClustersType] = {
    41: {
        "region_4ab": ("region_4a", "region_4b"),
        "region_4cd": ("region_4c", "region_4d"),
        "region_5ab": ("region_5a", "region_5b"),
        "region_5cd": ("region_5c", "region_5d"),
        "region_6ab": ("region_6a", "region_6b"),
        "region_6cd": ("region_6c", "region_6d"),
        "region_7ab": ("region_7a", "region_7b"),
        "region_7cd/12a": ("region_7c", "region_7d", "region_12a"),
        "region_12bc": ("region_12b", "region_12c"),
        "region_13": ("region_13a", "region_13b"),
        "region_8": ("region_8a", "region_8b", "region_8c"),  # mod (-1)
        "region_9": ("region_9a", "region_9b", "region_9c"),  # mod (-1)
        "region_10": ("region_10a", "region_10b", "region_10c"),  # mod (-1)
        "region_11": ("region_11a", "region_11b"),  # mod (-1)
        "region_(18/19)a": ("region_18a", "region_19a"),
        "region_(18/19)b": ("region_18b", "region_19b"),
    },
    45: {
        "region_4ab": ("region_4a", "region_4b"),  # new
        "region_4cd": ("region_4c", "region_4d"),
        "region_5ab": ("region_5a", "region_5b"),  # new
        "region_5cd": ("region_5c", "region_5d"),
        "region_6ab": ("region_6a", "region_6b"),  # new
        "region_6cd": ("region_6c", "region_6d"),
        "region_7ab": ("region_7a", "region_7b"),  # new
        "region_7cd/12a": ("region_7c", "region_7d", "region_12a"),  # mod (-1)
        "region_12bc": ("region_12b", "region_12c"),
        "region_13": ("region_13a", "region_13b"),
        "region_8bc": ("region_8b", "region_8c"),
        "region_9bc": ("region_9b", "region_9c"),
        "region_10bc": ("region_10b", "region_10c"),
        "region_(18/19)a": ("region_18a", "region_19a"),
        "region_(18/19)b": ("region_18b", "region_19b"),
    },
    50: {
        "region_4cd": ("region_4c", "region_4d"),  # new
        "region_5cd": ("region_5c", "region_5d"),  # new
        "region_6cd": ("region_6c", "region_6d"),  # new
        "region_7cd": ("region_7c", "region_7d"),  # new
        "region_12bc": ("region_12b", "region_12c"),  # new
        "region_13": ("region_13a", "region_13b"),
        "region_8bc": ("region_8b", "region_8c"),
        "region_9bc": ("region_9b", "region_9c"),
        "region_10bc": ("region_10b", "region_10c"),
        "region_(18/19)a": ("region_18a", "region_19a"),
        "region_(18/19)b": ("region_18b", "region_19b"),
    },
    55: {
        "region_13": ("region_13a", "region_13b"),
        "region_8bc": ("region_8b", "region_8c"),
        "region_9bc": ("region_9b", "region_9c"),
        "region_10bc": ("region_10b", "region_10c"),
        "region_(18/19)a": ("region_18a", "region_19a"),  # new
        "region_(18/19)b": ("region_18b", "region_19b"),  # new
    },
    57: {
        "region_13": ("region_13a", "region_13b"),  # new
        "region_8bc": ("region_8b", "region_8c"),
        "region_9bc": ("region_9b", "region_9c"),
        "region_10bc": ("region_10b", "region_10c"),
    },
    58: {
        "region_8bc": ("region_8b", "region_8c"),  # new
        "region_9bc": ("region_9b", "region_9c"),
        "region_10bc": ("region_10b", "region_10c"),
    },
    59: {
        "region_8bc": ("region_8b", "region_8c"),  # new
        "region_10bc": ("region_10b", "region_10c"),
    },
    60: {"region_10bc": ("region_10b", "region_10c")},  # new
    61: {},  # default, no recombine
}

clusters_rans_10: dict[int, RecombineClustersType] = {
    34: {
        "region_1bcd": ("region_1b", "region_1c", "region_1d"),
        "region_5ab": ("region_5a", "region_5b"),
        "region_5cd": ("region_5c", "region_5d"),
        "region_6ab": ("region_6a", "region_6b"),
        "region_6cd": ("region_6c", "region_6d"),
        "region_7": ("region_7a", "region_7b"),
        "region_10ab": ("region_10a", "region_10b"),
        "region_10cd": ("region_10c", "region_10d"),  # new
        "region_11ab": ("region_11a", "region_11b"),
        "region_11cd": ("region_11c", "region_11d"),  # new
        "region_12ab": ("region_12a", "region_12b"),
        "region_12cd": ("region_12c", "region_12d"),  # new
    },
    37: {
        "region_1bcd": ("region_1b", "region_1c", "region_1d"),  # mod (-1)
        "region_5ab": ("region_5a", "region_5b"),  # new
        "region_5cd": ("region_5c", "region_5d"),
        "region_6ab": ("region_6a", "region_6b"),  # new
        "region_6cd": ("region_6c", "region_6d"),
        "region_7": ("region_7a", "region_7b"),
        "region_10ab": ("region_10a", "region_10b"),
        "region_11ab": ("region_11a", "region_11b"),
        "region_12ab": ("region_12a", "region_12b"),
    },
    40: {
        "region_1bc": ("region_1b", "region_1c"),  # new
        "region_5cd": ("region_5c", "region_5d"),
        "region_6cd": ("region_6c", "region_6d"),
        "region_7": ("region_7a", "region_7b"),  # new
        "region_10ab": ("region_10a", "region_10b"),
        "region_11ab": ("region_11a", "region_11b"),
        "region_12ab": ("region_12a", "region_12b"),
    },
    42: {
        "region_5cd": ("region_5c", "region_5d"),  # new
        "region_6cd": ("region_6c", "region_6d"),  # new
        "region_10ab": ("region_10a", "region_10b"),
        "region_11ab": ("region_11a", "region_11b"),
        "region_12ab": ("region_12a", "region_12b"),
    },
    44: {
        "region_10ab": ("region_10a", "region_10b"),  # new
        "region_11ab": ("region_11a", "region_11b"),  # new
        "region_12ab": ("region_12a", "region_12b"),
    },
    46: {"region_12ab": ("region_12a", "region_12b")},  # new
    47: {},  # default, no recombine
}

COMBINATIONS_MAP: dict[str, dict[str, dict[int, RecombineClustersType]]] = {
    "RANS": {
        "0.00": clusters_rans_00,
        "1.00": clusters_rans_10,
    },
    "SBES": {
        "0.00": clusters_sbes_00,
        "0.60": clusters_sbes_06,
        "1.00": clusters_sbes_10,
    },
}


# mostly as functions so cluster_compare can find layout name and load from file
def combinedcluster_layoutname(HPS: float, cfd_solver: str, N_clusters: int) -> str:
    return crn_layout_name(HPS=HPS, cfd_solver=cfd_solver) + f"_N{N_clusters}"


def combinedcluster_layoutfname(HPS: float, cfd_solver: str, N_clusters: int) -> Path:
    return Path(
        "combined_clusters", combinedcluster_layoutname(HPS=HPS, cfd_solver=cfd_solver, N_clusters=N_clusters) + ".pkl"
    )


if __name__ == "__main__":
    from CFDCRN_KeroH2.bridge import layout_from_cfd
    from CFDCRN_KeroH2.CFD import CFDData
    from CFDCRN_KeroH2.chem import mechanisms
    from CFDCRN_KeroH2.CRN import CRN_inlet_params
    from CFDCRN_KeroH2.util import logtools, serializing

    logtools.LOGLEVEL = 4

    solver: Final = "RANS"
    HPS = 0.0

    cluster_map = COMBINATIONS_MAP[solver][f"{HPS:.2f}"]
    ip = CRN_inlet_params.init_from_default(HPS, mechanisms.z79)
    cfddata = CFDData(solver, HPS)
    for n_clusters, recombine_map in cluster_map.items():
        lname = combinedcluster_layoutname(HPS=HPS, cfd_solver=solver, N_clusters=n_clusters)
        layout = layout_from_cfd(cfddata, ip, solve_energy=False, recombine_clusters=recombine_map, layout_name=lname)
        serializing.save_to_file(layout, "CRN_layout", Path("combined_clusters", lname + ".pkl"))
