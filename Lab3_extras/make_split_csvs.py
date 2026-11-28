"""Gera data/train.csv, data/val.csv e data/test.csv a partir do manifesto do UTKFace.

Assim o treino e a avaliação usam SEMPRE os mesmos splits (o do prepare_utkface.py).

    python make_split_csvs.py
"""
from lab_common import DATA, load_manifest


def main():
    df = load_manifest()
    df = df[df.det_ok == 1]  # só as imagens com cara detetada (as que têm recorte)

    for split in ["train", "val", "test"]:
        part = df[df.split == split][["name", "age", "gender"]]
        # o load_samples() do train_attributes.py reconhece a coluna "filename"
        part = part.rename(columns={"name": "filename"})
        out = DATA / f"{split}.csv"
        part.to_csv(out, index=False)
        print(f"{split}: {len(part)} imagens -> {out}")


if __name__ == "__main__":
    main()