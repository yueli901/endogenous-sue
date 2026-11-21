# Generated tables

`generated_tables.tex` is the output of

    python reproduction/tools/build_tables.py

which reads `results/reproduce/` and prints, table by table, the LaTeX body rows and the numerical macros
the paper uses. Comment lines under a table name every marked cell. Rerunning the command on the same
records reproduces the file.
