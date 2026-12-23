# ORAssistant Frontend

## Overview

This is the frontend application for ORAssistant built using Next.js.

## Setup

### Prerequisites

To match CI, use the Node.js major version in the [Dockerfile](Dockerfile).

Corepack runs the Yarn version pinned by `packageManager` in [package.json](package.json).
Node.js 24 includes Corepack.
On Node.js 25 and later, run `npm install -g corepack`.
To install the same Corepack release as CI, use the version in the Dockerfile.

### Installation

Install dependencies:

```bash
corepack enable
yarn install
```

Yarn does not run dependency install scripts (`enableScripts: false` in
`.yarnrc.yml`). If a new dependency needs its script, add it under
`dependenciesMeta` in `package.json` with `built: true`.

### Development

To run the development server:

```bash
yarn dev
```

To format the source:

```bash
yarn format
```

To check formatting and lint without changing files:

```bash
yarn format-check
```

```bash
yarn lint
```

CI runs both checks on pull requests, matching `master` pushes, and manual
Secret CI dispatches.

## Configuration

1. Create a `.env` file in the root directory
2. Add your hosted backend link:

```
NEXT_PUBLIC_PROXY_ENDPOINT=http://localhost:8000
```

Note:

- You can generate a Gemini API key from [Google AI Studio](https://aistudio.google.com/)
