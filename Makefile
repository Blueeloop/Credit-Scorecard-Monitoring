.PHONY: data scorecard validate all

data:
	py -3 src/generate_data.py

scorecard:
	py -3 src/build_scorecard.py

validate:
	py -3 src/validate_data.py

all: data scorecard validate
