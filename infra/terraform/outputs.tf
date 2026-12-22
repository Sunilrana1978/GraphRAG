output "landing_bucket" {
  value = google_storage_bucket.landing.name
}

output "dlq_bucket" {
  value = google_storage_bucket.dlq.name
}

output "serving_service_account" {
  value = google_service_account.serving.email
}

output "ingest_service_account" {
  value = google_service_account.ingest.email
}
