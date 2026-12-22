# Bucket notifications -> Pub/Sub -> private ingestion service, with a dead-letter topic.

data "google_project" "this" {}

data "google_storage_project_service_account" "gcs" {}

locals {
  pubsub_agent = "serviceAccount:service-${data.google_project.this.number}@gcp-sa-pubsub.iam.gserviceaccount.com"
}

resource "google_pubsub_topic" "events" {
  name       = "graphrag-gcs-events"
  depends_on = [google_project_service.apis]
}

resource "google_pubsub_topic" "dead_letter" {
  name       = "graphrag-gcs-events-dead"
  depends_on = [google_project_service.apis]
}

# Keeps dead-lettered events until someone looks at them
resource "google_pubsub_subscription" "dead_letter" {
  name                       = "graphrag-gcs-events-dead"
  topic                      = google_pubsub_topic.dead_letter.id
  message_retention_duration = "604800s"
  expiration_policy {
    ttl = ""
  }
}

resource "google_pubsub_topic_iam_member" "gcs_publisher" {
  topic  = google_pubsub_topic.events.id
  role   = "roles/pubsub.publisher"
  member = "serviceAccount:${data.google_storage_project_service_account.gcs.email_address}"
}

resource "google_storage_notification" "landing" {
  bucket         = google_storage_bucket.landing.name
  topic          = google_pubsub_topic.events.id
  payload_format = "JSON_API_V1"
  event_types    = ["OBJECT_FINALIZE", "OBJECT_METADATA_UPDATE", "OBJECT_DELETE", "OBJECT_ARCHIVE"]
  depends_on     = [google_pubsub_topic_iam_member.gcs_publisher]
}

resource "google_service_account" "push" {
  account_id = "graphrag-push"
}

resource "google_cloud_run_v2_service_iam_member" "push_invoker" {
  count    = var.ingest_url == "" ? 0 : 1
  location = var.region
  name     = var.ingest_service_name
  role     = "roles/run.invoker"
  member   = "serviceAccount:${google_service_account.push.email}"
}

resource "google_pubsub_subscription" "ingest" {
  count                      = var.ingest_url == "" ? 0 : 1
  name                       = "graphrag-ingest"
  topic                      = google_pubsub_topic.events.id
  ack_deadline_seconds       = 600
  message_retention_duration = "604800s"

  push_config {
    push_endpoint = "${var.ingest_url}/"
    oidc_token {
      service_account_email = google_service_account.push.email
      audience              = var.ingest_url
    }
  }

  retry_policy {
    minimum_backoff = "30s"
    maximum_backoff = "600s"
  }

  dead_letter_policy {
    dead_letter_topic     = google_pubsub_topic.dead_letter.id
    max_delivery_attempts = 20
  }

  expiration_policy {
    ttl = ""
  }
}

resource "google_pubsub_topic_iam_member" "dead_letter_publisher" {
  topic  = google_pubsub_topic.dead_letter.id
  role   = "roles/pubsub.publisher"
  member = local.pubsub_agent
}

resource "google_pubsub_subscription_iam_member" "dead_letter_subscriber" {
  count        = var.ingest_url == "" ? 0 : 1
  subscription = google_pubsub_subscription.ingest[0].name
  role         = "roles/pubsub.subscriber"
  member       = local.pubsub_agent
}
