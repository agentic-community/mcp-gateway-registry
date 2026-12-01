import React from 'react';
import { render, screen } from '@testing-library/react';
import { MemoryRouter, Route, Routes } from 'react-router-dom';

import ProtectedRoute from '../ProtectedRoute';
import { savePostLoginRedirect } from '../../utils/postLoginRedirect';

const mockAuth: { user: unknown; loading: boolean } = { user: null, loading: false };

jest.mock('../../contexts/AuthContext', () => ({
  useAuth: () => mockAuth,
}));

jest.mock('../../contexts/ServerStatsContext', () => ({
  ServerStatsProvider: ({ children }: { children: React.ReactNode }) => <>{children}</>,
}));

function renderAt(path: string) {
  return render(
    <MemoryRouter initialEntries={[path]}>
      <Routes>
        <Route path="/login" element={<div>login page</div>} />
        <Route
          path="/"
          element={
            <ProtectedRoute>
              <div>dashboard</div>
            </ProtectedRoute>
          }
        />
        <Route
          path="/connected-accounts"
          element={
            <ProtectedRoute>
              <div>connected accounts</div>
            </ProtectedRoute>
          }
        />
      </Routes>
    </MemoryRouter>,
  );
}

describe('ProtectedRoute', () => {
  beforeEach(() => {
    sessionStorage.clear();
    mockAuth.user = null;
    mockAuth.loading = false;
  });

  it('sends a signed-out visitor to the login page', async () => {
    renderAt('/connected-accounts?server=/gitlab');

    expect(await screen.findByText('login page')).toBeInTheDocument();
  });

  it('remembers the requested page before sending to login', async () => {
    renderAt('/connected-accounts?server=/gitlab');
    await screen.findByText('login page');

    mockAuth.user = { username: 'alice' };
    renderAt('/');

    expect(await screen.findByText('connected accounts')).toBeInTheDocument();
  });

  it('stays on the dashboard when no page was requested', async () => {
    mockAuth.user = { username: 'alice' };

    renderAt('/');

    expect(await screen.findByText('dashboard')).toBeInTheDocument();
  });

  it('ignores a stale request after a normal visit to the dashboard', async () => {
    savePostLoginRedirect('/connected-accounts', Date.now() - 60 * 60 * 1000);
    mockAuth.user = { username: 'alice' };

    renderAt('/');

    expect(await screen.findByText('dashboard')).toBeInTheDocument();
  });
});
