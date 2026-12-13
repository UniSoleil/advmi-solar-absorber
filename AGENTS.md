# Project: Advanced Materials Informatics

- Python: conda env advmi only; never install outside it.
- Data: raw in data/raw/.
- Split fixed before any model; seeds in config.yaml.
- Test set stays closed until the final evaluation.
- Each step: print row counts + one sanity check.
- Never generate synthetic data as a fallback.
- Ask before deleting files.
