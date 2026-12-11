"""Study labels and identifiers for the candidate model selector."""

STUDY_GROUPS = {
    "Conventional models": {
        "Putirka1996": "Putirka et al. (1996)",
        "Putirka2003": "Putirka et al. (2003)",
        "Putirka_08": "Putirka (2008)",
        "Neave_Putirka_17": "Neave & Putirka (2017)",
        "Wang_21": "Wang et al. (2021)",
    },
    "Machine learning models": {
        "Petrelli20": "Petrelli et al. (2020)",
        "Higgins21": "Higgins et al. (2021)",
        "Jorgenson22": "Jorgenson et al. (2022)",
        "Chicchi23": "Chicchi et al. (2023)",
        "Agreda2024": "Ágreda-López et al. (2024)",
    },
}


def study_key(model) -> str:
    return type(model).__module__.rsplit(".", 1)[-1]
