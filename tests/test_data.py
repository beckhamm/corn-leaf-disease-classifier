import pytest

from leafnet.data import LABELS, group_split, index_images, leaf_group, load_array, random_split


@pytest.mark.parametrize("name,expected", [
    ("abc___RS_NLB 3931.JPG", "RS_NLB 3931"),
    ("abc___RS_NLB 3931 copy.JPG", "RS_NLB 3931"),
    ("abc___RS_NLB 3931 copy 2.jpg", "RS_NLB 3931"),
    ("abc___R.S_HL 8315 copy 2.jpg", "R.S_HL 8315"),
])
def test_leaf_group(name, expected):
    assert leaf_group(name) == expected


def test_group_split_has_no_leakage(fake_dataset):
    df = group_split(index_images(fake_dataset))
    per_group = df.groupby("group")["split"].nunique()
    assert (per_group == 1).all()                      # a leaf never appears in two splits
    assert set(df["split"]) == {"train", "val", "test"}
    for s in ("train", "test"):
        assert set(df.loc[df["split"] == s, "label"]) == set(LABELS)


def test_random_split_can_leak(fake_dataset):
    df = random_split(index_images(fake_dataset))
    assert (df.groupby("group")["split"].nunique() > 1).any()


def test_load_array_shape(fake_dataset):
    df = index_images(fake_dataset)
    x = load_array(df["path"][:5], size=24)
    assert x.shape == (5, 24, 24, 3) and x.dtype.name == "uint8"


def test_missing_data_dir_is_clear(tmp_path):
    with pytest.raises(FileNotFoundError, match="download_data"):
        index_images(tmp_path)
