#!/usr/bin/env python
"""Clean entrypoint for generating publication figures."""

from dairy_ml_pipeline.plotting import (
    create_breed_figure,
    create_milk_figure,
    create_weight_figure,
    load_Milk_data,
    load_weight_data,
)


def main():
    result_df, milk = load_Milk_data()
    create_milk_figure(result_df, milk, out_prefix="plots/Figure_Milk", show=False)

    binned_weight, raw_weight = load_weight_data("UpdatedWeight.csv")
    create_weight_figure(binned_weight, raw_weight, out_prefix="plots/Figure_Weight", show=False)

    create_breed_figure("UpdatedBreed.csv", out_prefix="plots/Figure_Breeds", show=False)


if __name__ == "__main__":
    main()
