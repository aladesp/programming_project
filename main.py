from pathlib import Path
from src.pipeline import run_pipeline


def main() -> None:
    project_root = Path(__file__).resolve().parent

    data_csv_path = project_root / "data" / "raw" / "DATA.csv"
    level_xlsx_path = project_root / "data" / "raw" / "LEVEL.xlsx"

    results_dir = project_root / "results"
    tables_dir = results_dir / "tables"
    figures_dir = results_dir / "figures"

    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    run_pipeline(
        data_csv_path=data_csv_path,
        level_xlsx_path=level_xlsx_path,
        tables_dir=tables_dir,
        figures_dir=figures_dir,
        random_state=42,
    )


if __name__ == "__main__":
    main()
