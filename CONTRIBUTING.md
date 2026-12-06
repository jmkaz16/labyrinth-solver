# Contributing

A few basic rules so we don't step on each other's toes.

## Language

Everything in this repo is in English: code, comments, docs and commit messages.

## Branches

- `main` only holds stable versions. Nobody works on it directly: it is
  updated through a pull request from `devel`.
- `devel` is where the day-to-day work happens.
- If you are working on something bigger, or you don't want to collide with
  someone else, create your own branch from `devel` and merge it back when it
  works. Name it after what you are doing, in kebab-case:
  `aruco-homography`, `servo-limits`, `pid-tuning`.

## Commits

Short, in English, in the imperative mood (as if giving an order to the
code), starting with a capital letter and without a final period.

- Good: `Add A* replanning`, `Fix serial timeout`
- Bad: `fixed stuff`, `Added a new thing.`