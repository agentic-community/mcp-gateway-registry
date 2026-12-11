import { useState, useEffect } from 'react';
import axios from 'axios';

const DEFAULT_UI_TITLE = 'AI Gateway & Registry';

/**
 * Name of the <meta> tag the registry writes into index.html with the
 * deployment's UI title (registry/utils/index_html.py UI_TITLE_META_NAME;
 * change both together). Reading it lets the first render show the title
 * without waiting for /api/version.
 */
const UI_TITLE_META_NAME = 'ui-title';

interface VersionResponse {
  version: string;
  ui_title?: string;
}

function _titleFromPage(): string | null {
  const meta = document.querySelector<HTMLMetaElement>(`meta[name="${UI_TITLE_META_NAME}"]`);
  const title = meta?.content.trim();
  return title ? title : null;
}

let cachedTitle: string | null = null;

export function useUiTitle(): string {
  const [title, setTitle] = useState<string>(
    () => cachedTitle ?? _titleFromPage() ?? DEFAULT_UI_TITLE,
  );

  useEffect(() => {
    if (cachedTitle) return;

    // The registry wrote the title into the page, so no request is needed. The
    // fetch below covers the Vite dev server and any shell served without it.
    const fromPage = _titleFromPage();
    if (fromPage) {
      cachedTitle = fromPage;
      return;
    }

    axios
      .get<VersionResponse>('/api/version')
      .then((res) => {
        const t = res.data.ui_title || DEFAULT_UI_TITLE;
        cachedTitle = t;
        setTitle(t);
      })
      .catch((err) => {
        console.error('Failed to load ui_title from /api/version:', err);
        cachedTitle = DEFAULT_UI_TITLE;
      });
  }, []);

  return title;
}
