#!/bin/bash
# Quick end-to-end test of the entire system

set -e

echo "=========================================="
echo "  VideoRecommender E2E TEST"
echo "=========================================="

# Colors
GREEN='\033[0;32m'
RED='\033[0;31m'
YELLOW='\033[1;33m'
NC='\033[0m'

check() {
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✅ $1${NC}"
    else
        echo -e "${RED}❌ $1${NC}"
        exit 1
    fi
}

echo -e "\n${YELLOW}Phase 1: Checking Services${NC}"
curl -s http://localhost:6333/health > /dev/null 2>&1
check "Qdrant is healthy"

redis-cli ping > /dev/null 2>&1
check "Redis is healthy"

curl -s http://localhost:8000/health > /dev/null 2>&1
check "API is healthy"

echo -e "\n${YELLOW}Phase 2: Checking Data${NC}"
VIDEO_COUNT=$(curl -s "http://localhost:6333/collections/videos" | python3 -c "import sys, json; print(json.load(sys.stdin).get('result', {}).get('points_count', 0))" 2>/dev/null || echo "0")
echo "Videos in database: $VIDEO_COUNT"
[ "$VIDEO_COUNT" -gt 0 ]
check "Videos exist in Qdrant"

USER_COUNT=$(ls -1 data/users/*.json 2>/dev/null | wc -l)
echo "Test users: $USER_COUNT"
[ "$USER_COUNT" -gt 0 ]
check "Test users exist"

echo -e "\n${GREEN}=========================================="
echo "  ALL TESTS PASSED! ✅"
echo "==========================================${NC}\n"
