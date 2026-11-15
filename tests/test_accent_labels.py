"""Accent label sets of the training scripts (scripts/finetune/ecapa_head.py, ecapa_finetune.py): the Common Voice
accents field -> label, per locale, and the label file / hyperparams an exported new-label model carries."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "finetune"))

from ecapa_head import ACCENT_RULES_BY_LOCALE, accent_label, accent_labels


@pytest.mark.parametrize(
    ("field", "locale", "label"),
    [
        ("United States English", "en", "us"),
        ("England English|Scottish English", "en", None),  # two labels
        ("Français du Canada", "fr", "canada"),
        ("Québécois", "fr", "canada"),
        ("Français de Belgique", "fr", "belgium"),
        ("Français de l'est de la France", "fr", "france"),
        ("Français de l’ouest de la France", "fr", "france"),  # typographic apostrophe
        ("Parisien", "fr", "france"),
        ("Français d’Algérie", "fr", "maghreb"),
        ("Français de Côte d’Ivoire", "fr", "west_central_africa"),
        ("Français du Mali", "fr", "west_central_africa"),
        ("Français de La Réunion", "fr", "indian_ocean"),
        ("Français d’Haïti", "fr", "caribbean"),
        ("Français d’Allemagne", "fr", "non_native"),
        ("Français des États-Unis", "fr", "non_native"),
        ("Neutre", "fr", None),
        ("Deutschland Deutsch", "de", "germany"),
        ("Deutschland Deutsch|Hochdeutsch", "de", "germany"),  # both parts agree
        ("Deutschland Deutsch|Schweizerdeutsch", "de", None),  # they do not
        ("Österreichisches Deutsch", "de", "austria"),
        ("Schweizerdeutsch", "de", "switzerland"),
        ("Russisch Deutsch", "de", "non_native"),
        ("Luxemburgisches Deutsch", "de", None),
        ("México", "es", "mexico"),
        # "México caribeño" inside the Caribbean choice must not count as Mexico
        (("Caribe: Cuba, Venezuela, Puerto Rico, República Dominicana, Panamá, Colombia caribeña, México caribeño, "
         "Costa del golfo de México"), "es", "caribbean"),
        ("España: Sur peninsular (Andalucia, Extremadura, Murcia)", "es", "spain_south"),
        ("España: Islas Canarias", "es", "canary_islands"),
        ("México|Andino-Pacífico: Colombia, Perú, Ecuador, oeste de Bolivia y Venezuela andina", "es", None),
        ("España: Catalunya", "es", None),
        ("Veneto", "it", None),  # no label set for Italian
        ("", "fr", None),
    ],
)
def test_accent_label(field: str, locale: str, label: str | None) -> None:
    assert accent_label(field, locale) == label


def test_label_sets() -> None:
    assert accent_labels("fr") == ["canada", "belgium", "switzerland", "france", "maghreb", "west_central_africa",
                                   "caribbean", "indian_ocean", "non_native"]
    assert accent_labels("de") == ["germany", "austria", "switzerland", "non_native"]
    assert len(accent_labels("es")) == 10
    assert len(accent_labels("en")) == 16
    assert set(ACCENT_RULES_BY_LOCALE) == {"fr", "de", "es"}


def test_write_new_labels_loads_as_a_label_file(tmp_path: Path) -> None:
    from audioanalizer.ecapa import LabelEncoder, load_hparams

    ecapa_finetune = pytest.importorskip("ecapa_finetune")
    hp = (
        "pretrained_path: Jzuluaga/accent-id-commonaccent_ecapa\n"
        "n_languages: 16 # Possible languages in the dataset\nemb_dim: 192\n"
        "classifier: !new:speechbrain.lobes.models.ECAPA_TDNN.Classifier\n"
        "    input_size: !ref <emb_dim>\n    out_neurons: !ref <n_languages>\n"
    )
    (tmp_path / "hyperparams.yaml").write_text(hp, encoding="utf-8")
    labels = accent_labels("de")
    ecapa_finetune.write_new_labels(tmp_path, "accent_encoder.txt", labels)
    enc = LabelEncoder.from_file(tmp_path / "accent_encoder.txt")
    assert enc.labels == labels
    assert enc.extras == {"starting_index": 0}
    doc = load_hparams(tmp_path / "hyperparams.yaml")
    assert doc["n_languages"] == 4
    with pytest.raises(SystemExit):  # no head-size line
        (tmp_path / "hyperparams.yaml").write_text("emb_dim: 192\n", encoding="utf-8")
        ecapa_finetune.write_new_labels(tmp_path, "accent_encoder.txt", labels)
