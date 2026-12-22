terraform {
  required_version = ">= 1.5"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = ">= 6.0"
    }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

resource "google_project_service" "apis" {
  for_each = toset([
    "spanner.googleapis.com",
    "aiplatform.googleapis.com",
    "run.googleapis.com",
    "pubsub.googleapis.com",
    "storage.googleapis.com",
    "artifactregistry.googleapis.com",
    "cloudbuild.googleapis.com",
  ])
  service            = each.value
  disable_on_destroy = false
}

resource "google_spanner_instance" "this" {
  count            = var.create_spanner_instance ? 1 : 0
  name             = var.spanner_instance
  display_name     = var.spanner_instance
  config           = "regional-${var.region}"
  edition          = "ENTERPRISE"
  processing_units = var.spanner_processing_units
  depends_on       = [google_project_service.apis]
}

resource "google_spanner_database" "this" {
  instance            = var.create_spanner_instance ? google_spanner_instance.this[0].name : var.spanner_instance
  name                = var.spanner_database
  deletion_protection = true

  dynamic "encryption_config" {
    for_each = var.kms_key_name == "" ? [] : [var.kms_key_name]
    content {
      kms_key_name = encryption_config.value
    }
  }

  depends_on = [google_project_service.apis]
}

resource "google_storage_bucket" "landing" {
  name                        = "${var.project_id}-graphrag-landing"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
}

resource "google_storage_bucket" "dlq" {
  name                        = "${var.project_id}-graphrag-dlq"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
}

resource "google_artifact_registry_repository" "this" {
  location      = var.region
  repository_id = "graphrag"
  format        = "DOCKER"
  depends_on    = [google_project_service.apis]
}

resource "google_service_account" "serving" {
  account_id = "graphrag-serving"
}

resource "google_service_account" "ingest" {
  account_id = "graphrag-ingest"
}

resource "google_spanner_database_iam_member" "serving" {
  instance = google_spanner_database.this.instance
  database = google_spanner_database.this.name
  role     = "roles/spanner.databaseReader"
  member   = "serviceAccount:${google_service_account.serving.email}"
}

resource "google_spanner_database_iam_member" "ingest" {
  instance = google_spanner_database.this.instance
  database = google_spanner_database.this.name
  role     = "roles/spanner.databaseUser"
  member   = "serviceAccount:${google_service_account.ingest.email}"
}

resource "google_project_iam_member" "serving" {
  for_each = toset(["roles/aiplatform.user", "roles/logging.logWriter", "roles/cloudtrace.agent"])
  project  = var.project_id
  role     = each.value
  member   = "serviceAccount:${google_service_account.serving.email}"
}

resource "google_project_iam_member" "ingest" {
  for_each = toset(["roles/aiplatform.user", "roles/logging.logWriter"])
  project  = var.project_id
  role     = each.value
  member   = "serviceAccount:${google_service_account.ingest.email}"
}

resource "google_storage_bucket_iam_member" "ingest_read" {
  bucket = google_storage_bucket.landing.name
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.ingest.email}"
}

resource "google_storage_bucket_iam_member" "ingest_dlq" {
  bucket = google_storage_bucket.dlq.name
  role   = "roles/storage.objectCreator"
  member = "serviceAccount:${google_service_account.ingest.email}"
}
