import React from 'react';
import { render } from '@testing-library/react';
import BrandLogo from '../BrandLogo';
import { BrandingManifest, EMPTY_MANIFEST } from '../../branding/manifest';

let mockManifest: BrandingManifest = EMPTY_MANIFEST;
jest.mock('../../contexts/BrandingContext', () => ({
  useBranding: () => ({ manifest: mockManifest, loaded: true }),
}));

const images = (container: HTMLElement) => Array.from(container.querySelectorAll('img'));

describe('BrandLogo', () => {
  beforeEach(() => {
    mockManifest = EMPTY_MANIFEST;
  });

  it('renders the built-in icon in both modes when nothing is branded', () => {
    const { container } = render(<BrandLogo />);
    expect(images(container)).toHaveLength(2);
    expect(images(container)[0].className).toContain('h-9');
  });

  it('renders nothing on the sign-in pages when nothing is branded', () => {
    const { container } = render(<BrandLogo brandedOnly />);
    expect(images(container)).toHaveLength(0);
  });

  it('renders the branded logos for each mode', () => {
    mockManifest = { ...EMPTY_MANIFEST, logo: { light: 'l.svg', dark: 'd.svg', alt: 'Acme' } };
    const [light, dark] = images(render(<BrandLogo brandedOnly />).container);
    expect(light.getAttribute('src')).toContain('/branding/l.svg');
    expect(dark.getAttribute('src')).toContain('/branding/d.svg');
    expect(light.getAttribute('alt')).toBe('Acme');
  });

  it('uses a single branded logo in both modes', () => {
    mockManifest = { ...EMPTY_MANIFEST, logo: { dark: 'd.svg' } };
    const [light, dark] = images(render(<BrandLogo />).container);
    expect(light.getAttribute('src')).toContain('/branding/d.svg');
    expect(dark.getAttribute('src')).toContain('/branding/d.svg');
  });

  it('ignores logo.height for the built-in icon', () => {
    mockManifest = { ...EMPTY_MANIFEST, logo: { height: 28 } };
    const [light] = images(render(<BrandLogo />).container);
    expect(light.style.height).toBe('');
    expect(light.className).toContain('h-9');
  });

  it('sets the height from the manifest instead of the default class', () => {
    mockManifest = { ...EMPTY_MANIFEST, logo: { light: 'l.svg', height: 28 } };
    const [light] = images(render(<BrandLogo />).container);
    expect(light.style.height).toBe('28px');
    expect(light.className).not.toContain('h-9');
  });
});
