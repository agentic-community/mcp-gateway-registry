import React, { useState, useEffect, useRef } from 'react';
import { useLocation, useSearchParams } from 'react-router-dom';
import axios from 'axios';
import { ExclamationTriangleIcon } from '@heroicons/react/24/outline';
import { useUiTitle } from '../hooks/useUiTitle';
import { isSafeUrl } from '../utils/safeUrl';

interface OAuthProvider {
  name: string;
  display_name: string;
  icon?: string;
}

/**
 * Router state the Logout page passes when it sends the user back here, so the
 * login page can tell an explicit sign-out apart from an expired session.
 */
export interface LoginLocationState {
  loggedOut?: boolean;
}

const DEFAULT_AUTH_SERVER_URL = 'http://localhost:8888';

/**
 * Decide whether the login page should skip its provider buttons and send the
 * browser straight to the identity provider.
 *
 * With one provider configured the page has a single button, so clicking it is
 * the only thing a user can do. The page stays on screen when the OAuth
 * callback came back with an error (redirecting again would loop on a
 * misconfigured provider) and right after an explicit sign-out (redirecting
 * would start a new sign-in the user did not ask for).
 */
export const shouldAutoRedirect = (
  providers: OAuthProvider[],
  hasError: boolean,
  loggedOut: boolean
): boolean => providers.length === 1 && !hasError && !loggedOut;

const Login: React.FC = () => {
  const [error, setError] = useState('');
  const [oauthProviders, setOauthProviders] = useState<OAuthProvider[]>([]);
  const [authServerUrl, setAuthServerUrl] = useState<string>('');
  const [redirectingTo, setRedirectingTo] = useState<OAuthProvider | null>(null);
  const autoRedirectStarted = useRef(false);
  const [searchParams] = useSearchParams();
  const location = useLocation();
  const loggedOut = Boolean((location.state as LoginLocationState | null)?.loggedOut);
  const uiTitle = useUiTitle();

  useEffect(() => {
    document.title = uiTitle;
  }, [uiTitle]);

  useEffect(() => {
    console.log('[Login] Component mounted, fetching OAuth providers...');

    // Check for error parameter from URL (e.g., from OAuth callback)
    const urlError = searchParams.get('error');
    if (urlError) {
      setError(decodeURIComponent(urlError));
    }

    const loadLoginOptions = async () => {
      const [serverUrl, providers] = await Promise.all([
        fetchAuthConfig(),
        fetchOAuthProviders(),
      ]);
      if (autoRedirectStarted.current) {
        return;
      }
      if (shouldAutoRedirect(providers, Boolean(urlError), loggedOut)) {
        autoRedirectStarted.current = true;
        console.log('[Login] Single provider configured, redirecting to', providers[0].name);
        setRedirectingTo(providers[0]);
        redirectToProvider(providers[0].name, serverUrl);
      }
    };
    loadLoginOptions();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [searchParams, loggedOut]);

    const fetchAuthConfig = async (): Promise<string> => {
        try {
            const response = await axios.get('/api/auth/config');
            const url = response.data.auth_server_url || '';
            setAuthServerUrl(url);
            return url;
        } catch (error) {
            console.error('Failed to fetch auth config:', error);
            // Fallback to localhost for development
            setAuthServerUrl(DEFAULT_AUTH_SERVER_URL);
            return DEFAULT_AUTH_SERVER_URL;
        }
    };

  // Log when oauthProviders state changes
  useEffect(() => {
    console.log('[Login] oauthProviders state changed:', oauthProviders);
  }, [oauthProviders]);

  const fetchOAuthProviders = async (): Promise<OAuthProvider[]> => {
    try {
      console.log('[Login] Fetching OAuth providers from /api/auth/providers');
      // Call the registry auth providers endpoint
      const response = await axios.get('/api/auth/providers');
      console.log('[Login] Response received:', response.data);
      console.log('[Login] Providers:', response.data.providers);
      const providers: OAuthProvider[] = response.data.providers || [];
      setOauthProviders(providers);
      console.log('[Login] State updated with', providers.length, 'providers');
      return providers;
    } catch (error) {
      console.error('[Login] Failed to fetch OAuth providers:', error);
      return [];
    }
  };

  const redirectToProvider = (provider: string, serverUrl: string) => {
    const currentOrigin = window.location.origin;
    // Get the base path from the <base> tag or default to '/'
    const baseElement = document.querySelector('base');
    const basePath = baseElement?.getAttribute('href') || '/';
    const redirectUri = encodeURIComponent(currentOrigin + basePath);

    // Use the auth server URL from config, fallback to localhost if not loaded
    // yet. authServerUrl comes from /api/auth/config (server-supplied), so treat
    // it as untrusted: only navigate to an http/https base, never a
    // javascript:/data: scheme. Fall back to the safe default otherwise.
    const configuredAuthUrl =
      serverUrl && isSafeUrl(serverUrl) ? serverUrl : DEFAULT_AUTH_SERVER_URL;
    window.location.href = `${configuredAuthUrl}/oauth2/login/${provider}?redirect_uri=${redirectUri}`;
  };

  const handleOAuthLogin = (provider: string) => {
    redirectToProvider(provider, authServerUrl);
  };

  return (
    <div className="min-h-screen bg-canvas flex flex-col justify-center py-12 sm:px-6 lg:px-8">
      <div className="sm:mx-auto sm:w-full sm:max-w-md">
        <h2 className="text-center text-3xl font-bold text-gray-900 dark:text-white">
          Sign in to {uiTitle}
        </h2>
        <p className="mt-2 text-center text-sm text-gray-600 dark:text-gray-400">
          Access your AI management dashboard
        </p>
      </div>

      <div className="mt-8 sm:mx-auto sm:w-full sm:max-w-md">
        <div className="card p-8">
          {error && (
            <div className="p-4 text-sm text-danger-700 bg-danger-50 border border-danger-200 rounded-lg dark:bg-danger-900/30 dark:text-danger-400 dark:border-danger-800 flex items-start space-x-2 mb-6">
              <ExclamationTriangleIcon className="h-5 w-5 flex-shrink-0 mt-0.5" />
              <span>{error}</span>
            </div>
          )}

          {/* Single provider: the browser is already on its way there */}
          {redirectingTo && (
            <p role="status" className="text-center text-sm text-gray-600 dark:text-gray-400">
              Redirecting to {redirectingTo.display_name}...
            </p>
          )}

          {/* OAuth Providers */}
          {!redirectingTo && oauthProviders.length > 0 && (
            <div className="space-y-3">
              {oauthProviders.map((provider) => (
                <button
                  key={provider.name}
                  onClick={() => handleOAuthLogin(provider.name)}
                  className="btn-secondary w-full py-3"
                >
                  <span>Continue with {provider.display_name}</span>
                </button>
              ))}
            </div>
          )}

          {/* Fallback when no providers are configured */}
          {oauthProviders.length === 0 && (
            <div className="text-center py-4">
              <p className="text-sm text-gray-500 dark:text-gray-400">
                No login methods are currently configured.
              </p>
              <p className="text-sm text-gray-500 dark:text-gray-400 mt-2">
                Please contact your administrator.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};

export default Login;
