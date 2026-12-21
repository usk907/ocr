# Unit tests and syntax checks

Executed the complete suite with the existing virtual environment.

~~~powershell
.venv/Scripts/python.exe -B -m unittest discover -s tests -v
~~~

All 169 tests passed, comprising the existing 156 and thirteen new tests. The new cases cover parent ambiguity, conflicting wheel counts, preservation of clean labeled acceptance, feature defaults, independent crop disagreement, metadata, lazy session reuse, bounded threads, cache reuse, model errors and weight integrity.

The full output is in [unittest.log](unittest.log). Syntax parsing passed for the modified runtime source, new adapter, new tests and targeted validation helpers.


The final confidence-isolation adjustment was followed by seven affected-image retests. Four separate flag-off API tests confirmed default acceptance safeguards. The initial 107-image sweep is retained. Final combined results use the latest affected-image response for each hash.
