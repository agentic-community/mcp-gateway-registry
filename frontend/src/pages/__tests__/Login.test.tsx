import React from 'react';
import { render, screen, waitFor } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import axios from 'axios';

import Login, { shouldAutoRedirect } from '../Login';

jest.mock('axios');
const mockedAxios = axios as jest.Mocked<typeof axios>;
jest.mock('../../hooks/useUiTitle', () => ({ useUiTitle: () => 'AI Gateway & Registry' }));

const AUTH_SERVER_URL = 'https://auth.example.test';
const KEYCLOAK = { name: 'keycloak', display_name: 'Keycloak' };
const ENTRA = { name: 'entra', display_name: 'Microsoft Entra ID' };

const mockAuthEndpoints = (providers: Array<{ name: string; display_name: string }>) => {
  mockedAxios.get.mockImplementation((url: string) => {
    if (url === '/api/auth/config') {
      return Promise.resolve({ data: { auth_server_url: AUTH_SERVER_URL } });
    }
    if (url === '/api/auth/providers') {
      return Promise.resolve({ data: { providers } });
    }
    return Promise.reject(new Error(`unexpected GET ${url}`));
  });
};

const renderLogin = (entry: string | { pathname: string; search?: string; state?: unknown } = '/login') =>
  render(
    <MemoryRouter initialEntries={[entry]}>
      <Login />
    </MemoryRouter>
  );

describe('shouldAutoRedirect', () => {
  it.each([
    ['one provider', [KEYCLOAK], false, false, true],
    ['no providers', [], false, false, false],
    ['two providers', [KEYCLOAK, ENTRA], false, false, false],
    ['one provider with a callback error', [KEYCLOAK], true, false, false],
    ['one provider after sign-out', [KEYCLOAK], false, true, false],
  ])('%s', (_name, providers, hasError, loggedOut, expected) => {
    expect(shouldAutoRedirect(providers, hasError, loggedOut)).toBe(expected);
  });
});

describe('Login', () => {
  const originalLocation = window.location;
  let hrefSetter: jest.Mock;

  beforeEach(() => {
    jest.clearAllMocks();
    jest.spyOn(console, 'log').mockImplementation(() => undefined);
    hrefSetter = jest.fn();
    // jsdom cannot navigate, so capture assignments to window.location.href.
    Object.defineProperty(window, 'location', {
      configurable: true,
      value: {
        origin: 'https://registry.example.test',
        get href() {
          return 'https://registry.example.test/login';
        },
        set href(value: string) {
          hrefSetter(value);
        },
      },
    });
  });

  afterEach(() => {
    Object.defineProperty(window, 'location', { configurable: true, value: originalLocation });
    jest.restoreAllMocks();
  });

  it('redirects straight to the provider when it is the only one configured', async () => {
    mockAuthEndpoints([KEYCLOAK]);

    renderLogin();

    await waitFor(() =>
      expect(hrefSetter).toHaveBeenCalledWith(
        `${AUTH_SERVER_URL}/oauth2/login/keycloak?redirect_uri=${encodeURIComponent(
          'https://registry.example.test/'
        )}`
      )
    );
    expect(hrefSetter).toHaveBeenCalledTimes(1);
    expect(screen.getByRole('status')).toHaveTextContent('Redirecting to Keycloak...');
    expect(screen.queryByRole('button', { name: /continue with keycloak/i })).not.toBeInTheDocument();
  });

  it('shows a button per provider when several are configured', async () => {
    mockAuthEndpoints([KEYCLOAK, ENTRA]);

    renderLogin();

    expect(await screen.findByRole('button', { name: 'Continue with Keycloak' })).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Continue with Microsoft Entra ID' })).toBeInTheDocument();
    expect(hrefSetter).not.toHaveBeenCalled();
  });

  it('stays on the page with the error when the OAuth callback failed', async () => {
    mockAuthEndpoints([KEYCLOAK]);

    renderLogin('/login?error=Access%20denied');

    expect(await screen.findByRole('button', { name: 'Continue with Keycloak' })).toBeInTheDocument();
    expect(screen.getByText('Access denied')).toBeInTheDocument();
    expect(hrefSetter).not.toHaveBeenCalled();
  });

  it('stays on the page after an explicit sign-out', async () => {
    mockAuthEndpoints([KEYCLOAK]);

    renderLogin({ pathname: '/login', state: { loggedOut: true } });

    expect(await screen.findByRole('button', { name: 'Continue with Keycloak' })).toBeInTheDocument();
    expect(hrefSetter).not.toHaveBeenCalled();
  });

  it('shows the no-providers message when none are configured', async () => {
    mockAuthEndpoints([]);

    renderLogin();

    expect(await screen.findByText('No login methods are currently configured.')).toBeInTheDocument();
    expect(hrefSetter).not.toHaveBeenCalled();
  });
});
