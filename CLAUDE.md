# Project Notes for Claude

## Python Environment

All project code must be run with the Anaconda base Python interpreter:

```
/opt/anaconda3/bin/python
/opt/anaconda3/bin/jupyter
```

The system Python (`/Library/Frameworks/Python.framework/Versions/3.13/bin/python3`) does not have the required packages (`torch`, `timm`, `torchvision`, etc.) and will fail on import.

## Thesis Journal Logging

Use the `thesis-journal` skill to log every meaningful moment in the project. This is mandatory, not optional — the journal feeds directly into thesis writing.

Log proactively whenever any of the following occur:
- An architectural or technical decision is made (use `/log-decision`)
- An experiment is run and results are available (use `/log-result`)
- A bug is found and fixed with a non-obvious root cause (use `/thesis-log`)
- A new idea, hypothesis, or observation surfaces during work (use `/thesis-log`)

When in doubt, log it. A short note now saves hours of reconstruction later.
