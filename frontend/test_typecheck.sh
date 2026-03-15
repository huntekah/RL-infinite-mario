#!/bin/bash
# Type-checks the frontend TypeScript files.
# Returns 0 on success, non-zero on type errors.
cd "$(dirname "$0")"
npx tsc --noEmit 2>&1
