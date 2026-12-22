#!/usr/bin/env bash
# Deploy the A2A + REST service to Cloud Run. Run `terraform apply` first.
set -euo pipefail

: "${PROJECT_ID:?set PROJECT_ID}"
: "${JWT_JWKS_URL:?set JWT_JWKS_URL (your IdP keys endpoint)}"
: "${JWT_ISSUER:?set JWT_ISSUER}"
: "${JWT_AUDIENCE:?set JWT_AUDIENCE}"
REGION="${REGION:-us-west1}"
SERVICE_NAME="${SERVICE_NAME:-graphrag-a2a}"
SA_NAME="${SA_NAME:-graphrag-serving}"
SA="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"

# "^##^" makes "##" the separator, so values may contain commas
ENV_VARS="^##^ENVIRONMENT=prod##GCP_PROJECT=${PROJECT_ID}##GCP_LOCATION=${REGION}"
ENV_VARS+="##GENAI_LOCATION=${GENAI_LOCATION:-global}"
ENV_VARS+="##SPANNER_INSTANCE=${SPANNER_INSTANCE:-graphrag}##SPANNER_DATABASE=${SPANNER_DATABASE:-knowledge-graph}"
ENV_VARS+="##JWT_JWKS_URL=${JWT_JWKS_URL}##JWT_ISSUER=${JWT_ISSUER}##JWT_AUDIENCE=${JWT_AUDIENCE}"
ENV_VARS+="##JWT_GROUPS_CLAIM=${JWT_GROUPS_CLAIM:-groups}##JWT_REALM=${JWT_REALM:-graphrag}"
ENV_VARS+="##ADMIN_CORPUS_GROUP=${ADMIN_CORPUS_GROUP:-full-corpus}"
ENV_VARS+="##OAUTH_AUTHORIZATION_URL=${OAUTH_AUTHORIZATION_URL:-}##OAUTH_TOKEN_URL=${OAUTH_TOKEN_URL:-}"
ENV_VARS+="##OAUTH_SCHEME_NAME=${OAUTH_SCHEME_NAME:-oauth2}"

# Sessions and tasks are held in memory, so keep one instance until a shared store is added
gcloud run deploy "$SERVICE_NAME" \
  --project "$PROJECT_ID" --region "$REGION" --source . \
  --service-account "$SA" \
  --no-allow-unauthenticated \
  --cpu 2 --memory 2Gi --max-instances 1 \
  --set-env-vars "$ENV_VARS"

URL="$(gcloud run services describe "$SERVICE_NAME" --project "$PROJECT_ID" --region "$REGION" --format 'value(status.url)')"
gcloud run services update "$SERVICE_NAME" --project "$PROJECT_ID" --region "$REGION" \
  --update-env-vars "PUBLIC_BASE_URL=${URL}"

echo "Deployed: ${URL}"
echo "Grant callers roles/run.invoker on this service."
