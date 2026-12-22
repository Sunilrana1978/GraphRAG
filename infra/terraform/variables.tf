variable "project_id" {
  type = string
}

variable "region" {
  type    = string
  default = "us-west1"
}

variable "create_spanner_instance" {
  description = "false uses an existing Enterprise instance"
  type        = bool
  default     = false
}

variable "spanner_instance" {
  type    = string
  default = "graphrag"
}

variable "spanner_database" {
  type    = string
  default = "knowledge-graph"
}

variable "spanner_processing_units" {
  type    = number
  default = 100
}

variable "kms_key_name" {
  description = "CMEK for the database. Can only be set at creation; empty means Google-managed."
  type        = string
  default     = ""
}

variable "ingest_url" {
  description = "URL of the ingestion Cloud Run service. Leave empty on the first apply."
  type        = string
  default     = ""
}

variable "ingest_service_name" {
  type    = string
  default = "graphrag-ingest"
}
