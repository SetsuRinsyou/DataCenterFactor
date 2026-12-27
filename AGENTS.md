# AGENTS.md

## Project Overview

This Python framework supports financial factor research and backtesting, providing reliable, consistent validation and backtesting for factor development. It currently focuses on basic daily and minute-level factors, with a minimal workflow for data loading, factor calculation, and backtesting to support experiments using your own data.

## Project Fundamentals

### Development Environment

- Use Python as the primary programming language.
- Use a virtual environment within the project to isolate dependencies and manage their versions.

### Data Management

- Use DuckDB for data storage and queries.
- Store shared data in `data/`, and experiment-specific data and artifacts in the corresponding `exps/` subdirectory.
- Source databases in `data/` store the following categories in separate tables:
  - Trading calendar data
  - Market data
  - Fundamental data
  - Industry and other classifications
  - Index constituents
  - Macroeconomic conditions
  - Other information as needed
- Databases of calculated factors in `data/` store the following in separate tables:
  - Raw factor information
  - Factor values processed using established methods
- All data fetching for the databases is handled by `download_utils/`.
  - This directory contains the fetching logic and details for the different tables.
  - Each business table must have a clearly designated primary maintenance script; related auxiliary tables may be maintained in the same script.
  - When adding data, first consider whether it belongs in an existing table based on its meaning, and update the corresponding fetching script. Otherwise, create a new table and fetching script.
  - API keys used to fetch table data must be read from environment variables and must not be embedded in scripts.

### Functional Responsibilities

- `data_manager.py`: The data manager, responsible for read-only queries, formatting, and organizing data.
  - Provide reading interfaces by data category, with consistent alignment of dates, stocks, and fields.
  - Check required tables and fields during initialization, and load the trading calendar, stock universe, and related information.
  - Use read-only connections to access source databases, minute-level databases, and previously generated factor databases.
- `factor_base.py`: The factor base class, defining the core factor calculation workflow.
  - The base class coordinates data retrieval, daily calculation, and evaluation; factors declare their data requirements through parameters.
  - Factor subclasses declare their data dependencies and implement daily calculation logic.
  - Factors are conceptually calculated after each day's market close, so they may use that day's closing prices and other available information.
- `eval_plot.py`: The evaluation plotting module.
  - Plot RankIC and display related statistics.
  - Plot cumulative returns from daily group net asset values and display metrics such as drawdown.
- `run_pipeline.py`: The execution pipeline, connecting data management, factor calculation, backtesting, and plotting.
  - Configure execution through command-line arguments.
  - Call existing modules for data loading, factor calculation, group net asset value calculation, and plotting; calculate IC statistics and save factor values within this script.
  - Currently, only factor values are written to the output database. Statistics are printed, and net asset value plots are saved to files.
- Data contracts:
  - The daily data interface returns already-adjusted `open/high/low/close` prices; factors must not adjust them again. Minute-level prices and units remain as supplied; do not apply assumptions about daily price adjustment to them.
  - Factors may use only information actually available as of the signal date. Align financial data by announcement date or actual availability date; do not determine availability solely from the reporting period.
  - Generate the factor at the close of day T, buy at the close of T+1, and sell at the close of T+1+N after holding for N trading days. All date offsets refer to trading days.
  - The evaluation return is `close(T+1+N) / close(T+1) - 1`, with a consistent price adjustment convention for `close`.
  - Do not compound overlapping N-day evaluation returns as daily portfolio returns. Value actual portfolio holdings on each trading day, and calculate drawdown from the complete daily net asset value path.
  - When using previously stored factors, declare dependencies through `factor_fields` and receive factor matrices through `factor_data`. The matrices must be aligned by date and stock and include data only through the signal date; missing values remain NaN.

### Experiment Management

- Manage experiments under `exps/`. Create a new subdirectory under `exps/` for each new experiment, named `exp_YYYYMMDD_EXPNAME`, where `YYYYMMDD` is the experiment date and `EXPNAME` is its name.
- Experiments may read shared project data. Store experiment-specific databases, new scripts, intermediate results, final results, and reports in the corresponding experiment directory. Existing shared scripts may be called directly.

### Other Files and Directories

- `tmp/`: Temporary files.
- `postprocess/`: Primarily scripts that perform independent operations on factor databases.
- `export_factor_csv.py`: Exports factor values from factor databases to CSV files for further analysis and use.

## Project Operations

This section sets out principles for vibe coding so that the project remains understandable and maintainable by humans while allowing coding agents to execute instructions efficiently. It aims to prevent misuse of vibe coding from making the project unmaintainable.

### Virtual Environment

- Always:
  - Before running tests, scripts, or experiments, check for a project-local environment and prefer `./.venv/bin/python`. If it is absent, check `venv`, `.env`, and `env`. Only if none exist should you look for system Python or an active Conda environment.
  - If the interpreter path is uncertain, verify it by running the selected interpreter with `-c "import sys; print(sys.executable)"` before proceeding.
  - If a dependency is missing, first check the interpreter path and the packages installed in that environment.
- Ask me first:
  - Before adding, removing, upgrading, or downgrading dependencies, provide the reason and exact commands. If a missing dependency requires switching environments, first explain the target environment and the reason.
- Never:
  - Change virtual environment dependencies without authorization, or automatically switch to another environment because of a dependency error.

### Databases

- Always:
  - Fetch new data by first writing or modifying a script, then executing it.
  - Before writing or modifying a script, read the provided documentation page for the specific API to inform the implementation.
  - Give each business table a clearly designated primary maintenance script. Related auxiliary tables may be maintained in the same script; avoid combining fetching logic for unrelated business tables.
  - Before writing to the actual database, validate fields, primary keys, and write logic on a small data sample.
  - Temporary database operations without a saved script are permitted after receiving my explicit instructions.
  - For tasks limited to adding columns, use a script to add and populate the new columns incrementally, preserving existing rows, primary keys, and values in existing columns. Verify row counts, primary key sets, and existing column values before and after the operation.
- Ask me first:
  - If schema changes, historical data backfills, overwrites, or rebuilds exceed the authorized scope, first explain their impact.
- Never:
  - Modify database tables, fields, or data without authorization to accommodate code.

### Factors

- Always:
  - New factors must inherit from the base class, declare the required data, and implement daily calculation logic.
  - By default, modify only the corresponding factor file. If required data is missing or existing interfaces cannot support the calculation, first explain the missing fields, required changes, and affected scope.
  - Once data supplementation is authorized, follow [Project Operations - Experiment Instructions](#databases). Complete and validate the additional data before implementing the factor.
- Ask me first:
  - Implementing a factor requires expanding the scope to include unauthorized changes to download scripts, the framework, or databases.
  - The established factor definition needs to change, or approximate fields or substitute formulas are needed.
- Never:
  - Modify the framework's factor invocation flow or raw data without authorization merely to simplify factor calculation.
  - Use approximate fields or substitute formulas without confirmation, or describe a proxy implementation as strictly matching the original definition.

### Experiments

- Always:
  - Give each experiment its own directory.
  - Store new experiment scripts, experiment-specific databases, intermediate results, final results, and reports in that directory. Existing shared data and scripts may be read or called directly.
  - Check output paths before invoking an existing entry point. Currently, `run_pipeline.py` places its output database in `data/` by default and writes net asset value plots to `tmp/plots/`; experiments must not simply reuse these artifact paths.
  - If an existing entry point cannot satisfy experiment isolation requirements, first explain the limitation and the proposed solution. Do not directly modify the framework to bypass the constraint.
  - Apply experimental changes to the existing framework only after receiving my explicit instructions.
  - Follow [Background Experiments](#background-experiments) when running experiments.
  - Include logging when designing experiment functionality, and keep all log output within the experiment directory.
- Ask me first:
  - Adding or changing data processing or evaluation conventions has not yet been authorized, such as normalization, outlier removal, or missing-value imputation.
- Never:
  - Directly modify framework code in the project root to carry out an experiment.
  - Store experiment results outside the experiment directory or write experiment-generated results directly to a source database.

### General Rules

- Within the authorized scope, independently choose the solution with the smallest change that satisfies the established definitions. Merely finding a simpler implementation does not require asking.
- Request confirmation only when an action requires expanding the scope, changing data or calculation conventions, changing dependencies, performing an unauthorized data overwrite, or a similar change.
- Existing explicit authorization remains valid; do not ask again. All "Ask me first" rules above apply to actions that have not yet been authorized.
- Group questions where possible, and raise additional necessary questions if they arise during execution. While awaiting confirmation, continue work that does not depend on that decision; wait for a response before performing actions that require confirmation.

## Coding Standards

This section defines implementation standards to ensure correctness and human readability.

### Correctness

- Always:
  - Validate formulas, edge cases, time alignment, and real-data samples as needed for the change. Successful execution alone does not establish correctness.
  - For factor tasks, record valid-value counts, missingness, and sample calculation results.
  - On completion, report the files changed, validation methods, actual scope completed, and anything left unverified. Passing a small sample does not mean a full run has completed.
  - Short code snippets without saved scripts may be used to check whether functions behave as expected.

### Simplicity

- Always:
  - Split functions according to responsibilities and reuse needs. Do not add functions or intermediate abstractions merely to satisfy a prescribed structure.
  - Prefer explicit parameters for business logic functions. Use `*args, **kwargs` where necessary, such as forwarding arguments to third-party interfaces.
  - Prefer existing variables, attributes, and their names in function interfaces. Minimize changes when modifying function parameters.
  - Use lowercase names with underscores for functions, retaining Python special methods. Follow the existing style when deciding whether ordinary helper function names should begin with an underscore.
  - Use uppercase names for module-level constants. Follow existing naming conventions for other module variables, and place them in the files responsible for them.
  - Use CamelCase for new class names.
- Never:
  - Use variadic parameters unnecessarily to obscure the actual input requirements of business logic functions.

### Readability

- Always:
  - Document the purpose, parameters, return values, and key constraints of public interfaces and complex logic. Keep descriptions of simple functions brief.
  - Add necessary comments at key points to explain intent and approach.
  - Keep code simple and understandable to humans. Optimize when there are explicit performance requirements while preserving correctness and readability.
- Never:
  - Write excessively long lines of code.
  - Nest functions or code blocks too deeply.

## Background Experiments

For backtesting, training, or evaluation tasks expected to take a long time, the main agent may invoke `experiment-runner` to launch a background experiment.

Before invoking it, the main agent must:

- Finish debugging the experiment code and parameters.
- Complete a minimal end-to-end validation.
- Confirm that logging, data paths, and output paths work correctly.
- Provide the final experiment command, ready to execute.

`experiment-runner` is responsible only for:

- Launching validated experiments.
- Running experiments in independent background processes.
- Starting a non-AI monitoring script.
- Confirming that the experiment has started successfully.
- Returning the `run_id`, process/session information, and log paths.

After the experiment starts successfully, the main agent does not wait for it to finish and may continue with other tasks.

The monitoring script handles routine process and log checks; do not use an agent for continuous polling.

When an experiment's status needs to be checked, prefer invoking `experiment-runner` again to read existing status files instead of reanalyzing the entire project or full logs.

The main agent handles issues involving code, data, parameters, factor definitions, backtesting conventions, or experiment design. `experiment-runner` must not modify research logic on its own.

The detailed execution protocol for `experiment-runner` is documented in:
`.codex/agents/experiment-runner/PLAYBOOK.md`
