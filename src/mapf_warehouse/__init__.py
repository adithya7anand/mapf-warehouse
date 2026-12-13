def main() -> None:
    """Run the experiment CLI through the installed console command."""
    from mapf_warehouse.experiments.__main__ import main as experiments_main

    experiments_main()
