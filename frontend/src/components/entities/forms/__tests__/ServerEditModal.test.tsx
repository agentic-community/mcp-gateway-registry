import React, { useState } from 'react';
import { render, screen, fireEvent, within } from '@testing-library/react';
import ServerEditModal, { ServerEditForm } from '../ServerEditModal';

const baseForm: ServerEditForm = {
  name: 'My Server',
  path: '/my-server',
  proxyPass: 'http://localhost:8080',
  description: 'desc',
  tags: ['a', 'b'],
  license: 'MIT',
  num_tools: 3,
  mcp_endpoint: '',
  metadata: '',
  auth_scheme: 'none',
  auth_credential: '',
  auth_header_name: 'X-API-Key',
  oauth_token_url: '',
  oauth_client_id: '',
  oauth_client_secret: '',
  oauth_scopes: '',
  oauth_token_auth_style: 'post_body',
  oauth_resource: '',
  status: 'active',
  deployment: 'remote',
  local_runtime: {
    type: 'npx',
    package: '',
    version: '',
    image_digest: '',
    argList: [],
    envRows: [],
  },
  custom_headers: [],
  egress_auth_mode: 'none',
  egress_provider: '',
  egress_client_id: '',
  egress_client_secret: '',
  egress_scopes: '',
  egress_custom_authorize_url: '',
  egress_custom_token_url: '',
  egress_custom_token_auth_style: '',
  egress_custom_resource: '',
  egress_expected_issuer: '',
  egress_target_audience: '',
  egress_list_tools_before_consent: false,
  egress_re_register: false,
  oauth_discovery_enabled: false,
  oauth_discovery_provider: '',
  oauth_discovery_client_id: '',
  oauth_discovery_client_secret: '',
  oauth_discovery_scopes: '',
  oauth_discovery_custom_authorize_url: '',
  oauth_discovery_custom_token_url: '',
  oauth_discovery_custom_scope_separator: '',
  oauth_discovery_custom_token_auth_style: '',
  oauth_discovery_custom_resource: '',
  oauth_discovery_expected_issuer: '',
};

// Harness that owns the form state so controlled-input edits are observable.
function Harness({
  initial = baseForm,
  onSave = jest.fn(),
  onClose = jest.fn(),
  loading = false,
  egressEnabled = false,
  withGateway = true,
}: {
  initial?: ServerEditForm;
  onSave?: () => void;
  onClose?: () => void;
  loading?: boolean;
  egressEnabled?: boolean;
  withGateway?: boolean;
}) {
  const [form, setForm] = useState<ServerEditForm>(initial);
  return (
    <ServerEditModal
      serverName={form.name}
      form={form}
      setForm={setForm}
      loading={loading}
      egressEnabled={egressEnabled}
      withGateway={withGateway}
      onSave={onSave}
      onClose={onClose}
    />
  );
}

describe('ServerEditModal', () => {
  it('renders the header and pre-fills fields from the form', () => {
    render(<Harness />);
    expect(screen.getByText('Edit Server: My Server')).toBeInTheDocument();
    expect(screen.getByDisplayValue('My Server')).toBeInTheDocument();
    expect(screen.getByDisplayValue('http://localhost:8080')).toBeInTheDocument();
    expect(screen.getByDisplayValue('a,b')).toBeInTheDocument();
  });

  it('edits a controlled field', () => {
    render(<Harness />);
    const nameInput = screen.getByDisplayValue('My Server');
    fireEvent.change(nameInput, { target: { value: 'Renamed' } });
    expect(screen.getByText('Edit Server: Renamed')).toBeInTheDocument();
  });

  it('shows the proxy pass field for remote', () => {
    render(<Harness />);
    expect(screen.getByText('Proxy Pass URL *')).toBeInTheDocument();
  });

  it('hides the proxy pass field for local deployments', () => {
    render(<Harness initial={{ ...baseForm, deployment: 'local' }} />);
    expect(screen.queryByText('Proxy Pass URL *')).not.toBeInTheDocument();
  });

  it('reveals the credential input when an auth scheme is chosen', () => {
    render(<Harness />);
    // No password (credential) input while the scheme is "none".
    expect(
      document.querySelector('input[type="password"]'),
    ).not.toBeInTheDocument();
    fireEvent.change(screen.getByDisplayValue('None'), { target: { value: 'bearer' } });
    expect(document.querySelector('input[type="password"]')).toBeInTheDocument();
  });

  it('calls onSave when the form is submitted', () => {
    const onSave = jest.fn();
    render(<Harness onSave={onSave} />);
    fireEvent.click(screen.getByRole('button', { name: 'Save Changes' }));
    expect(onSave).toHaveBeenCalled();
  });

  it('calls onClose when cancel is clicked', () => {
    const onClose = jest.fn();
    render(<Harness onClose={onClose} />);
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }));
    expect(onClose).toHaveBeenCalled();
  });

  it('disables the save button and shows Saving while loading', () => {
    render(<Harness loading />);
    const save = screen.getByRole('button', { name: 'Saving...' });
    expect(save).toBeDisabled();
  });

  it('hides the egress section when the feature is disabled', () => {
    render(<Harness egressEnabled={false} />);
    expect(screen.queryByText('Egress Auth')).not.toBeInTheDocument();
  });

  it('shows the egress section for remote servers when the feature is enabled', () => {
    render(<Harness egressEnabled />);
    expect(screen.getByText('Egress Auth')).toBeInTheDocument();
  });

  it('hides the egress section for local deployments even when enabled', () => {
    render(<Harness initial={{ ...baseForm, deployment: 'local' }} egressEnabled />);
    expect(screen.queryByText('Egress Auth')).not.toBeInTheDocument();
  });

  it('hides the egress section in registry-only mode even when the feature is enabled', () => {
    render(<Harness egressEnabled withGateway={false} />);
    expect(screen.queryByText('Egress Auth')).not.toBeInTheDocument();
  });

  it('hides the discovery-identity block while the flag is off', () => {
    render(<Harness egressEnabled />);
    // The toggle is offered, but the config block stays collapsed.
    expect(
      screen.getByRole('checkbox', { name: /Discovery Identity \(OAuth 2\.1\)/ }),
    ).not.toBeChecked();
    expect(
      screen.queryByRole('heading', { name: 'Discovery Identity (OAuth 2.1)' }),
    ).not.toBeInTheDocument();
  });

  it('reveals the discovery-identity block when the flag is on', () => {
    render(<Harness initial={{ ...baseForm, oauth_discovery_enabled: true }} egressEnabled />);
    expect(
      screen.getByRole('heading', { name: 'Discovery Identity (OAuth 2.1)' }),
    ).toBeInTheDocument();
  });

  it('reveals the discovery-identity block when the toggle is checked', () => {
    render(<Harness egressEnabled />);
    fireEvent.click(
      screen.getByRole('checkbox', { name: /Discovery Identity \(OAuth 2\.1\)/ }),
    );
    expect(
      screen.getByRole('heading', { name: 'Discovery Identity (OAuth 2.1)' }),
    ).toBeInTheDocument();
  });

  it('offers no discovery identity when the egress feature is disabled', () => {
    // Discovery borrows a vaulted per-user token, which the backend only vends
    // when EGRESS_AUTH_ENABLED — so neither the toggle nor the block may show,
    // even for a server that already has discovery enabled.
    render(
      <Harness
        initial={{ ...baseForm, oauth_discovery_enabled: true }}
        egressEnabled={false}
      />,
    );
    expect(
      screen.queryByRole('checkbox', { name: /Discovery Identity \(OAuth 2\.1\)/ }),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByRole('heading', { name: 'Discovery Identity (OAuth 2.1)' }),
    ).not.toBeInTheDocument();
  });

  it('offers no discovery identity in registry-only mode', () => {
    render(
      <Harness
        initial={{ ...baseForm, oauth_discovery_enabled: true }}
        egressEnabled
        withGateway={false}
      />,
    );
    expect(
      screen.queryByRole('checkbox', { name: /Discovery Identity \(OAuth 2\.1\)/ }),
    ).not.toBeInTheDocument();
    expect(
      screen.queryByRole('heading', { name: 'Discovery Identity (OAuth 2.1)' }),
    ).not.toBeInTheDocument();
  });

  it('warns that a discovery identity is inert alongside an explicit scheme', () => {
    // The two are orthogonal in the DATA MODEL -- a server may carry both, and the
    // backend stores both -- but they are NOT both effective. resolve_discovery_bearer
    // bows out for any explicit auth_scheme, because a resolved OAuth bearer
    // short-circuits the header builders and would silently drop the static
    // credential. An earlier revision of this test asserted both simply rendering,
    // which let an operator configure a discovery identity, complete an interactive
    // OAuth consent, and vault a token nothing ever reads. The UI must say so.
    render(
      <Harness
        initial={{ ...baseForm, auth_scheme: 'bearer', oauth_discovery_enabled: true }}
        egressEnabled
      />,
    );
    // Both are still editable -- the config is storable, just not in effect.
    expect(
      screen.getByPlaceholderText('Leave blank to keep current credential'),
    ).toHaveAttribute('type', 'password');
    expect(
      screen.getByRole('heading', { name: 'Discovery Identity (OAuth 2.1)' }),
    ).toBeInTheDocument();
    // ...and the operator is told which one actually wins.
    expect(screen.getByText(/Not in effect/)).toBeInTheDocument();
  });

  it('does not warn when the scheme is none, where discovery does apply', () => {
    render(
      <Harness
        initial={{ ...baseForm, auth_scheme: 'none', oauth_discovery_enabled: true }}
        egressEnabled
      />,
    );
    expect(screen.queryByText(/Not in effect/)).not.toBeInTheDocument();
  });

  it('disables discovery Connect when no provider is selected', () => {
    render(<Harness initial={{ ...baseForm, oauth_discovery_enabled: true }} egressEnabled />);
    expect(
      screen.getByRole('button', { name: 'Connect account for discovery' }),
    ).toBeDisabled();
  });

  it('enables discovery Connect for a saved config but disables it on unsaved edits', () => {
    render(
      <Harness
        initial={{
          ...baseForm,
          oauth_discovery_enabled: true,
          oauth_discovery_provider: 'github',
          oauth_discovery_client_id: 'abc',
        }}
        egressEnabled
      />,
    );
    expect(
      screen.getByRole('button', { name: 'Connect account for discovery' }),
    ).toBeEnabled();
    // Editing a discovery field diverges from the saved snapshot -> Connect
    // disabled until the change is saved (it would otherwise consent against
    // the stale saved client).
    fireEvent.change(screen.getByDisplayValue('abc'), { target: { value: 'xyz' } });
    expect(
      screen.getByRole('button', { name: 'Connect account for discovery' }),
    ).toBeDisabled();
  });

  it('shows the target audience field only in obo_exchange mode', () => {
    render(<Harness initial={{ ...baseForm, egress_auth_mode: 'obo_exchange' }} egressEnabled />);
    expect(screen.getByText('Target Audience')).toBeInTheDocument();
    // 3LO provider picker is hidden in obo_exchange mode.
    expect(screen.queryByText('Provider')).not.toBeInTheDocument();
  });

  it('shows the provider picker in oauth_user mode, not the target audience', () => {
    render(<Harness initial={{ ...baseForm, egress_auth_mode: 'oauth_user' }} egressEnabled />);
    expect(screen.getByText('Provider')).toBeInTheDocument();
    expect(screen.queryByText('Target Audience')).not.toBeInTheDocument();
  });

  it('shows the provider field in pat mode, not the target audience or a header input', () => {
    render(<Harness initial={{ ...baseForm, egress_auth_mode: 'pat' }} egressEnabled />);
    expect(screen.getByText('Provider (vault key)')).toBeInTheDocument();
    // pat inherits the inject header from Backend Authentication: no header inputs here.
    expect(screen.queryByText('Auth header name')).not.toBeInTheDocument();
    expect(screen.queryByText('Value prefix')).not.toBeInTheDocument();
    expect(screen.queryByText('Target Audience')).not.toBeInTheDocument();
    // pat needs only a provider (no client id/secret fields).
    expect(screen.queryByText('Client ID')).not.toBeInTheDocument();
  });

  it('shows token auth style and resource fields for a custom provider', () => {
    render(
      <Harness
        initial={{ ...baseForm, egress_auth_mode: 'oauth_user', egress_provider: 'custom' }}
        egressEnabled
      />,
    );
    expect(screen.getByText('Token Endpoint Authentication')).toBeInTheDocument();
    expect(screen.getByText('Resource (RFC 8707, optional)')).toBeInTheDocument();
    // Confidential styles (default post_body) still show the secret field.
    expect(screen.getByText('Client Secret')).toBeInTheDocument();
  });

  it('hides the client secret field for a custom public client (token auth none)', () => {
    render(
      <Harness
        initial={{
          ...baseForm,
          egress_auth_mode: 'oauth_user',
          egress_provider: 'custom',
          egress_custom_token_auth_style: 'none',
        }}
        egressEnabled
      />,
    );
    expect(screen.queryByText('Client Secret')).not.toBeInTheDocument();
  });

  describe('atlassian-rovo provider', () => {
    const OPTION = /Atlassian Rovo MCP/;
    const oauthUser = { ...baseForm, egress_auth_mode: 'oauth_user' as const };

    function providerSelect(): HTMLSelectElement {
      return screen.getByRole('option', { name: OPTION }).closest('select') as HTMLSelectElement;
    }

    // The form labels are plain <label> siblings of their input, so the input is found from its label.
    function inputFor(label: string): HTMLInputElement {
      return screen.getByText(label).parentElement?.querySelector('input') as HTMLInputElement;
    }

    it('offers atlassian-rovo next to the classic atlassian provider', () => {
      render(<Harness initial={oauthUser} egressEnabled />);
      const select = providerSelect();
      expect(within(select).getByRole('option', { name: OPTION })).toHaveValue('atlassian-rovo');
      expect(within(select).getByRole('option', { name: /Atlassian \(classic 3LO app\)/ })).toHaveValue(
        'atlassian',
      );
    });

    it('asks for no client secret and marks the client id optional', () => {
      render(
        <Harness initial={{ ...oauthUser, egress_provider: 'atlassian-rovo' }} egressEnabled />,
      );
      expect(screen.getByText('Client ID (optional)')).toBeInTheDocument();
      expect(screen.queryByText('Client Secret')).not.toBeInTheDocument();
      expect(screen.getByText(/No client ID or secret is needed/)).toBeInTheDocument();
      expect(screen.getByText(/organization admin must allow the gateway domain/)).toBeInTheDocument();
      expect(screen.queryByText(/Register this callback URL/)).not.toBeInTheDocument();
    });

    it('keeps the client id and secret fields for the classic atlassian provider', () => {
      render(
        <Harness
          initial={{
            ...oauthUser,
            egress_provider: 'atlassian',
            egress_client_id: 'classic-client',
            egress_client_secret: 'classic-secret', // pragma: allowlist secret
          }}
          egressEnabled
        />,
      );
      expect(screen.getByText('Client ID')).toBeInTheDocument();
      expect(screen.getByText('Client Secret')).toBeInTheDocument();
      expect(inputFor('Client ID')).toHaveValue('classic-client');
      expect(inputFor('Client Secret')).toHaveValue('classic-secret');
      expect(screen.getByText(/Register this callback URL/)).toBeInTheDocument();
      expect(screen.queryByLabelText('Register a new client')).not.toBeInTheDocument();
    });

    it('offers the register-a-new-client checkbox only for atlassian-rovo', () => {
      render(
        <Harness initial={{ ...oauthUser, egress_provider: 'atlassian-rovo' }} egressEnabled />,
      );
      const box = screen.getByLabelText('Register a new client');
      expect(box).not.toBeChecked();
      fireEvent.click(box);
      expect(box).toBeChecked();
    });

    it('clears an operator client id and secret when switching to atlassian-rovo', () => {
      render(
        <Harness
          initial={{
            ...oauthUser,
            egress_provider: 'atlassian',
            egress_client_id: 'classic-client',
            egress_client_secret: 'classic-secret', // pragma: allowlist secret
          }}
          egressEnabled
        />,
      );
      fireEvent.change(providerSelect(), { target: { value: 'atlassian-rovo' } });
      expect(screen.getByText('Client ID (optional)')).toBeInTheDocument();
      const clientId = screen.getByPlaceholderText(/the gateway registers one/);
      expect(clientId).toHaveValue('');
    });

    it.each(['atlassian', 'github', 'custom'])(
      'clears a typed client id and secret when switching from atlassian-rovo to %s',
      (provider) => {
        render(
          <Harness
            initial={{
              ...oauthUser,
              egress_provider: 'atlassian-rovo',
              egress_client_id: 'typed-client',
              egress_client_secret: 'stale-secret', // pragma: allowlist secret
            }}
            egressEnabled
          />,
        );
        // The rovo form hides the secret field, so the stale secret is only in form state here.
        expect(screen.queryByText('Client Secret')).not.toBeInTheDocument();
        fireEvent.change(providerSelect(), { target: { value: provider } });
        expect(screen.getByText('Client Secret')).toBeInTheDocument();
        expect(inputFor('Client ID')).toHaveValue('');
        expect(inputFor('Client Secret')).toHaveValue('');
      },
    );

    it('disables the client id input while register a new client is ticked', () => {
      render(
        <Harness
          initial={{
            ...oauthUser,
            egress_provider: 'atlassian-rovo',
            egress_client_id: 'stored-client',
          }}
          egressEnabled
        />,
      );
      const clientId = inputFor('Client ID (optional)');
      expect(clientId).toBeEnabled();
      fireEvent.click(screen.getByLabelText('Register a new client'));
      expect(clientId).toBeDisabled();
      expect(clientId).toHaveValue('stored-client');
    });

    function discoverySelect(): HTMLSelectElement {
      return screen
        .getByRole('option', { name: 'Custom (OAuth 2.1)' })
        .closest('select') as HTMLSelectElement;
    }

    it('offers atlassian-rovo for the discovery identity, labelled as reusing the egress client', () => {
      render(
        <Harness
          initial={{ ...baseForm, oauth_discovery_enabled: true, egress_auth_mode: 'oauth_user' }}
          egressEnabled
        />,
      );
      // The egress picker keeps its own Rovo option; the discovery one has a distinct label.
      expect(screen.getAllByRole('option', { name: OPTION })).toHaveLength(1);
      const select = discoverySelect();
      expect(
        within(select).getByRole('option', { name: 'Atlassian Rovo (reuses the egress client)' }),
      ).toBeInTheDocument();
      expect(within(select).getByRole('option', { name: 'Atlassian' })).toBeInTheDocument();
    });

    it('hides the discovery client fields for atlassian-rovo and clears a typed client', () => {
      render(
        <Harness
          initial={{
            ...baseForm,
            oauth_discovery_enabled: true,
            oauth_discovery_provider: 'custom',
            oauth_discovery_client_id: 'typed-client',
            oauth_discovery_client_secret: 'typed-secret', // pragma: allowlist secret
          }}
          egressEnabled
        />,
      );
      fireEvent.change(discoverySelect(), { target: { value: 'atlassian-rovo' } });
      expect(screen.getByText(/Uses the client the gateway registered/)).toBeInTheDocument();
      expect(screen.queryByText('Client Secret')).not.toBeInTheDocument();
      // Switching back shows the client ID field again, emptied by the switch.
      fireEvent.change(discoverySelect(), { target: { value: 'github' } });
      expect(inputFor('Client ID')).toHaveValue('');
    });
  });

  it('no longer says the resource indicator is needed for Atlassian Rovo', () => {
    render(
      <Harness
        initial={{ ...baseForm, egress_auth_mode: 'oauth_user', egress_provider: 'custom' }}
        egressEnabled
      />,
    );
    expect(screen.queryByText(/\(Atlassian Rovo, Datadog\)/)).not.toBeInTheDocument();
    expect(screen.getByText(/pick the Atlassian Rovo MCP provider instead/)).toBeInTheDocument();
  });

  it('shows neither provider nor target audience when egress mode is none', () => {
    render(<Harness initial={{ ...baseForm, egress_auth_mode: 'none' }} egressEnabled />);
    expect(screen.getByText('Egress Auth')).toBeInTheDocument();
    expect(screen.queryByText('Provider')).not.toBeInTheDocument();
    expect(screen.queryByText('Target Audience')).not.toBeInTheDocument();
  });

  describe('list tools before consent (issue #1986)', () => {
    const LABEL_TEXT = "List this server's tools before a user connects";

    it.each(['oauth_user', 'pat'] as const)('offers the checkbox in %s mode', (mode) => {
      render(<Harness initial={{ ...baseForm, egress_auth_mode: mode }} egressEnabled />);
      expect(screen.getByLabelText(LABEL_TEXT)).not.toBeChecked();
    });

    it.each(['none', 'obo_exchange'] as const)('hides the checkbox in %s mode', (mode) => {
      render(<Harness initial={{ ...baseForm, egress_auth_mode: mode }} egressEnabled />);
      expect(screen.queryByLabelText(LABEL_TEXT)).not.toBeInTheDocument();
    });

    it('toggles the form value', () => {
      render(<Harness initial={{ ...baseForm, egress_auth_mode: 'pat' }} egressEnabled />);
      fireEvent.click(screen.getByLabelText(LABEL_TEXT));
      expect(screen.getByLabelText(LABEL_TEXT)).toBeChecked();
    });

    it('warns when the server has no stored tools', () => {
      render(
        <Harness
          initial={{
            ...baseForm,
            egress_auth_mode: 'pat',
            egress_list_tools_before_consent: true,
            num_tools: 0,
          }}
          egressEnabled
        />
      );
      expect(screen.getByText(/no stored tools yet/)).toBeInTheDocument();
    });

    it('does not warn when the server has stored tools', () => {
      render(
        <Harness
          initial={{ ...baseForm, egress_auth_mode: 'pat', egress_list_tools_before_consent: true }}
          egressEnabled
        />
      );
      expect(screen.queryByText(/no stored tools yet/)).not.toBeInTheDocument();
    });
  });
});

describe('ServerEditModal backend URL changes', () => {
  const NOTICE = /Changing the backend URL removes the stored credential/;
  const withCredential: ServerEditForm = { ...baseForm, auth_scheme: 'bearer' };

  it('shows no repoint notice when the URL is unchanged', () => {
    render(<Harness initial={withCredential} />);
    fireEvent.change(screen.getByDisplayValue('desc'), { target: { value: 'new text' } });
    expect(screen.queryByText(NOTICE)).not.toBeInTheDocument();
  });

  it('shows the notice when the proxy URL changes, and hides it when changed back', () => {
    render(<Harness initial={withCredential} />);
    const url = screen.getByDisplayValue('http://localhost:8080');
    fireEvent.change(url, { target: { value: 'http://localhost:8080/' } });
    expect(screen.getByText(NOTICE)).toBeInTheDocument();
    fireEvent.change(url, { target: { value: 'http://localhost:8080' } });
    expect(screen.queryByText(NOTICE)).not.toBeInTheDocument();
  });

  it('shows the notice when only the MCP endpoint changes', () => {
    render(<Harness initial={withCredential} />);
    fireEvent.change(
      screen.getByPlaceholderText('Custom MCP endpoint URL (overrides default)'),
      { target: { value: 'https://other.example.net/mcp' } },
    );
    expect(screen.getByText(NOTICE)).toBeInTheDocument();
  });

  it('shows no notice when the server stores no credential or headers', () => {
    render(<Harness />);
    fireEvent.change(screen.getByDisplayValue('http://localhost:8080'), {
      target: { value: 'https://other.example.net/mcp' },
    });
    expect(screen.queryByText(NOTICE)).not.toBeInTheDocument();
  });

  it('shows the notice for stored custom headers even with no auth scheme', () => {
    render(
      <Harness initial={{ ...baseForm, custom_headers: [{ name: 'X-Key', value: '' }] }} />,
    );
    fireEvent.change(screen.getByDisplayValue('http://localhost:8080'), {
      target: { value: 'https://other.example.net/mcp' },
    });
    expect(screen.getByText(NOTICE)).toBeInTheDocument();
  });

  it('adds the OBO sentence for an obo_exchange server', () => {
    render(<Harness initial={{ ...withCredential, egress_auth_mode: 'obo_exchange' }} />);
    fireEvent.change(screen.getByDisplayValue('http://localhost:8080'), {
      target: { value: 'https://other.example.net/mcp' },
    });
    expect(screen.getByText(/OBO egress will be turned off/)).toBeInTheDocument();
  });

  it('treats a hidden backend URL as optional, with a hint', () => {
    render(<Harness initial={{ ...withCredential, proxyPass: '' }} />);
    expect(screen.getByText('Proxy Pass URL')).toBeInTheDocument();
    expect(screen.queryByText('Proxy Pass URL *')).not.toBeInTheDocument();
    expect(
      screen.getByText('Hidden. Leave blank to keep the current backend URL.'),
    ).toBeInTheDocument();
    expect(screen.getByPlaceholderText('Hidden')).not.toBeRequired();
    expect(screen.queryByText(NOTICE)).not.toBeInTheDocument();
  });

  it('keeps the URL required when it is visible', () => {
    render(<Harness initial={withCredential} />);
    expect(screen.getByDisplayValue('http://localhost:8080')).toBeRequired();
  });

  it('saves a description-only edit with the loaded URL untouched', () => {
    const onSave = jest.fn();
    const Probe = () => {
      const [form, setForm] = useState<ServerEditForm>(withCredential);
      return (
        <>
          <ServerEditModal
            serverName={form.name}
            form={form}
            setForm={setForm}
            loading={false}
            egressEnabled={false}
            withGateway={true}
            onSave={() => onSave(form)}
            onClose={jest.fn()}
          />
        </>
      );
    };
    render(<Probe />);
    fireEvent.change(screen.getByDisplayValue('desc'), { target: { value: 'new text' } });
    fireEvent.click(screen.getByText('Save Changes'));
    expect(onSave).toHaveBeenCalledTimes(1);
    expect(onSave.mock.calls[0][0].proxyPass).toBe('http://localhost:8080');
    expect(onSave.mock.calls[0][0].mcp_endpoint).toBe('');
  });
});
