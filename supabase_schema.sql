-- Run this script in your Supabase project's SQL Editor.
-- It creates the manuscript_sessions and qa_messages tables, enables Row-Level Security,
-- and sets up the private 'manuscripts' storage bucket for original uploaded images.

create extension if not exists pgcrypto;

-- 1. Manuscript translation sessions
create table if not exists public.manuscript_sessions (
    id uuid primary key default gen_random_uuid(),
    user_id uuid not null references auth.users(id) on delete cascade,
    filename text not null,
    source_lang text not null,
    image_path text,
    ocr_text text not null default '',
    translated_text text not null default '',
    postprocessed_text text not null default '',
    created_at timestamptz not null default now()
);

alter table public.manuscript_sessions enable row level security;

create policy "Users can view own manuscript sessions"
    on public.manuscript_sessions for select
    using (auth.uid() = user_id);

create policy "Users can insert own manuscript sessions"
    on public.manuscript_sessions for insert
    with check (auth.uid() = user_id);

create policy "Users can delete own manuscript sessions"
    on public.manuscript_sessions for delete
    using (auth.uid() = user_id);

-- 2. RAG Q&A conversation history per manuscript session
create table if not exists public.qa_messages (
    id uuid primary key default gen_random_uuid(),
    session_id uuid not null references public.manuscript_sessions(id) on delete cascade,
    user_id uuid not null references auth.users(id) on delete cascade,
    role text not null check (role in ('user', 'assistant')),
    content text not null,
    created_at timestamptz not null default now()
);

alter table public.qa_messages enable row level security;

create policy "Users can view own QA messages"
    on public.qa_messages for select
    using (auth.uid() = user_id);

create policy "Users can insert own QA messages"
    on public.qa_messages for insert
    with check (auth.uid() = user_id);

-- 3. Private storage bucket for original manuscript images
insert into storage.buckets (id, name, public)
values ('manuscripts', 'manuscripts', false)
on conflict (id) do nothing;

create policy "Users can upload own manuscript images"
    on storage.objects for insert
    with check (
        bucket_id = 'manuscripts'
        and auth.uid()::text = (storage.foldername(name))[1]
    );

create policy "Users can view own manuscript images"
    on storage.objects for select
    using (
        bucket_id = 'manuscripts'
        and auth.uid()::text = (storage.foldername(name))[1]
    );

create policy "Users can delete own manuscript images"
    on storage.objects for delete
    using (
        bucket_id = 'manuscripts'
        and auth.uid()::text = (storage.foldername(name))[1]
    );
