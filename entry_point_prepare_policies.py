
import json
from pathlib import Path

import numpy as np
import pandas as pd


DATA_PATH = Path("data/ToyCar_StudentProject.xlsx")
OUTPUT_PATH = Path("data/first_stage_policies.json")

NOMINAL_PATH = Path("plots/deterministic/first_stage_policy.json")
STOCHASTIC_PATH = Path("plots/stochastic/first_stage_policy.json")
ROBUST_PATH = Path("plots/robust/equipment_purchases.csv")

GAMMAS = (1, 2, 3)


def validate_policy(values, equipment):
    values = {str(k): v for k, v in values.items()}
    expected = set(equipment)

    if set(values) != expected:
        raise ValueError(
            f"equipment mismatch\n"
            f"missing: {expected - set(values)}\n"
            f"unexpected: {set(values) - expected}"
        )

    policy = {}

    for e in equipment:
        value = float(values[e])

        if (
            not np.isfinite(value)
            or value < 0
            or not np.isclose(value, round(value), atol=1e-5)
        ):
            raise ValueError(f"invalid purchase quantity: {e}={value}")

        policy[e] = int(round(value))

    return policy


def load_policy_json(path, name, equipment):
    if not path.is_file():
        raise FileNotFoundError(f"missing file: {path}")

    with open(path, encoding="utf-8") as f:
        content = json.load(f)

    if name not in content:
        raise ValueError(f"missing policy '{name}' in {path}")

    return validate_policy(content[name], equipment)


def load_robust_policies(path, equipment):
    if not path.is_file():
        raise FileNotFoundError(f"missing file: {path}")

    df = pd.read_csv(path)

    df.columns = [str(c).strip() for c in df.columns]

    # find the gamma column
    gamma_col = next(
        (c for c in df.columns if c.lower() == "gamma"),
        None,
    )

    if gamma_col is None:
        raise ValueError(
            f"no gamma column in {path}\n"
            f"available columns: {df.columns.tolist()}"
        )

    df[gamma_col] = pd.to_numeric(df[gamma_col], errors="coerce")

    equipment_col = next(
        (
            c for c in df.columns
            if c.lower() in (
                "equipment", "equipement",
                "equipment_id", "equipement_id",
            )
        ),
        None,
    )

    quantity_col = next(
        (
            c for c in df.columns
            if c.lower() in (
                "quantity", "purchased", "purchase",
                "value", "y", "count",
            )
        ),
        None,
    )

    policies = {}

    for gamma in GAMMAS:
        subset = df[
            np.isclose(
                df[gamma_col].to_numpy(dtype=float),
                gamma,
                atol=1e-6,
            )
        ]

        if subset.empty:
            raise ValueError(
                f"gamma={gamma} not found in {path}\n"
                f"available values: {sorted(df[gamma_col].dropna().unique())}"
            )

        if equipment_col is not None and quantity_col is not None:
            # long format: gamma, equipment, quantity
            if subset[equipment_col].astype(str).duplicated().any():
                raise ValueError(f"duplicate equipment for gamma={gamma}")

            values = dict(
                zip(
                    subset[equipment_col].astype(str),
                    subset[quantity_col],
                )
            )

        else:
            # wide format: gamma, equipment_1, equipment_2, ...
            if len(subset) != 1:
                raise ValueError(
                    f"expected one row for gamma={gamma}, "
                    f"found {len(subset)}"
                )

            row = subset.iloc[0].to_dict()
            values = {
                e: row[e]
                for e in equipment
                if e in row
            }

        policies[f"robust_gamma_{gamma}"] = validate_policy(
            values, equipment
        )

    return policies


def main():
    equipment_df = pd.read_excel(
        DATA_PATH,
        sheet_name="Equipements",
        index_col=0,
    )
    equipment = [str(e) for e in equipment_df.index]

    policies = {
        "nominal": load_policy_json(
            NOMINAL_PATH, "nominal", equipment
        ),
        "stochastic": load_policy_json(
            STOCHASTIC_PATH, "stochastic", equipment
        ),
    }

    policies.update(
        load_robust_policies(ROBUST_PATH, equipment)
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(policies, f, indent=2, ensure_ascii=False)

    print("\nfirst-stage policies:")
    print(pd.DataFrame(policies).T.to_string())

    print(f"\nsaved: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
