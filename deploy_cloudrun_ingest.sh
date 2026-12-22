#!/usr/bin/env bash
# Build and deploy the ingestion service, then re-run Terraform with the printed URL.
set -euo pipefail

: "${PROJECT_ID:?set PROJECT_ID}"
: "${LANDING_BUCKET:?set LANDING_BUCKET}"
: "${DLQ_BUCKET:?set DLQ_BUCKET}"
REGION="${REGION:-us-west1}"
SERVICE_NAME="${SERVICE_NAME:-graphrag-ingest}"
SA="${SA_NAME:-graphrag-ingest}@${PROJECT_ID}.iam.gserviceaccount.com"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPOSITORY:-graphrag}/ingest:latest"

config="$(mktemp)"
trap 'rm -f "$config"' EXIT
cat > "$config" <<YAML
steps:
  - name: gcr.io/cloud-builders/docker
    args: ["build", "-f", "Dockerfile.ingest", "-t", "${IMAGE}", "."]
images: ["${IMAGE}"]
options:
  machineType: E2_HIGHCPU_8
timeout: 3600s
YAML
gcloud builds submit --project "$PROJECT_ID" --config "$config" .

# One request at a time on one instance: entity resolution is single-writer
gcloud run deploy "$SERVICE_NAME" \
  --project "$PROJECT_ID" --region "$REGION" --image "$IMAGE" \
  --service-account "$SA" \
  --no-allow-unauthenticated \
  --concurrency 1 --max-instances 1 --cpu 4 --memory 8Gi --timeout 600 \
  --set-env-vars "^##^GCP_PROJECT=${PROJECT_ID}##GCP_LOCATION=${REGION}##GENAI_LOCATION=${GENAI_LOCATION:-global}##SPANNER_INSTANCE=${SPANNER_INSTANCE:-graphrag}##SPANNER_DATABASE=${SPANNER_DATABASE:-knowledge-graph}##LANDING_BUCKET=${LANDING_BUCKET}##DLQ_BUCKET=${DLQ_BUCKET}##ADMIN_CORPUS_GROUP=${ADMIN_CORPUS_GROUP:-full-corpus}"

gcloud run services describe "$SERVICE_NAME" --project "$PROJECT_ID" --region "$REGION" --format 'value(status.url)'
