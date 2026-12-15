.DEFAULT_GOAL := help
.PHONY: help test verify check deploy

help test verify deploy:
	@go run ./cmd/suite $@

check: verify
