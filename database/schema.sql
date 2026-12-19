create table if not exists public.profiles (
  id uuid primary key references auth.users(id) on delete cascade,
  email text,
  full_name text,
  role text not null default 'user' check (role in ('user', 'admin')),
  is_active boolean not null default true,
  created_at timestamptz not null default now()
);

create table if not exists public.model_evaluations (
  id bigserial primary key,
  model_id text not null unique check (model_id in ('gym', 'calisthenics', 'bodybuilding')),
  dataset_version text,
  precision_score numeric,
  recall_score numeric,
  f1_score numeric,
  map50 numeric,
  map50_95 numeric,
  conf_threshold numeric,
  iou_threshold numeric,
  test_images int,
  test_boxes int,
  updated_at timestamptz not null default now()
);

create table if not exists public.detections (
  id uuid primary key default gen_random_uuid(),
  user_id uuid references public.profiles(id) on delete cascade,
  batch_id uuid,
  model_id text not null,
  model_version text,
  source_type text not null check (source_type in ('upload', 'batch', 'camera')),
  image_name text,
  confidence_threshold numeric,
  inference_ms numeric,
  total_objects int not null default 0,
  class_counts jsonb not null default '{}'::jsonb,
  predictions jsonb not null default '[]'::jsonb,
  created_at timestamptz not null default now()
);

create table if not exists public.detection_feedback (
  id uuid primary key default gen_random_uuid(),
  detection_id uuid references public.detections(id) on delete cascade,
  user_id uuid references public.profiles(id) on delete cascade,
  feedback_type text not null check (feedback_type in ('wrong_label', 'false_detection', 'missed_object')),
  expected_class text,
  notes text,
  status text not null default 'open' check (status in ('open', 'reviewed')),
  created_at timestamptz not null default now()
);
