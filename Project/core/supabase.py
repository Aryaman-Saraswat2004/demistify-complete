from supabase import create_client
from dotenv import load_dotenv
import logging
import os

load_dotenv()
logger = logging.getLogger(__name__)

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY")

# Local mode (CLAUDE.md): if SUPABASE_URL is unset, sync is skipped entirely and
# indexes live on local disk only. create_client(None, None) raises immediately,
# so this must stay conditional -- an unset SUPABASE_URL previously crashed the
# whole app at import time, before any endpoint could run.
SUPABASE_ENABLED = bool(SUPABASE_URL and SUPABASE_SERVICE_KEY)

if SUPABASE_ENABLED:
    supabase = create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)
else:
    supabase = None
    logger.info("SUPABASE_URL not set — running in local mode, Supabase sync disabled.")