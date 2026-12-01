import React from 'react';
import { useLocation, useNavigate } from 'react-router-dom';
import { useAuth } from '../contexts/AuthContext';
import { ServerStatsProvider } from '../contexts/ServerStatsContext';
import { useEffect } from 'react';
import { consumePostLoginRedirect, savePostLoginRedirect } from '../utils/postLoginRedirect';

interface ProtectedRouteProps {
  children: React.ReactNode;
}

const ProtectedRoute: React.FC<ProtectedRouteProps> = ({ children }) => {
  const { user, loading } = useAuth();
  const navigate = useNavigate();
  const location = useLocation();

  useEffect(() => {
    if (loading) {
      return;
    }
    if (!user) {
      // Remember the requested page so the login can come back to it.
      savePostLoginRedirect(`${location.pathname}${location.search}${location.hash}`);
      navigate('/login', { replace: true });
      return;
    }
    // The OAuth login always returns to the app root: resume the requested page.
    if (location.pathname === '/') {
      const target = consumePostLoginRedirect();
      if (target) {
        navigate(target, { replace: true });
      }
    }
  }, [loading, user, navigate, location.pathname, location.search, location.hash]);

  if (loading) {
    return (
      <div className="min-h-screen flex items-center justify-center">
        <div className="animate-spin rounded-full h-12 w-12 border-b-2 border-primary-600"></div>
      </div>
    );
  }

  if (!user) {
    return null;
  }

  return <ServerStatsProvider>{children}</ServerStatsProvider>;
};

export default ProtectedRoute;
