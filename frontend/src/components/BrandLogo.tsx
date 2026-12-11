import React from 'react';
import clsx from 'clsx';
import { useBranding } from '../contexts/BrandingContext';
import { brandingAssetUrl } from '../branding/manifest';
import logoOnLight from '../assets/icon-on-light.svg';
import logoOnDark from '../assets/icon-on-dark.svg';

interface BrandLogoProps {
  /** Render nothing unless the deployment ships its own logo (the sign-in and sign-out pages). */
  brandedOnly?: boolean;
  className?: string;
}

/**
 * The deployment's logo, one image per color mode so each keeps its own colors.
 * A branded logo may be a wordmark, so it keeps its aspect ratio; a deployment
 * that ships only one logo uses it in both modes. `logo.height` from the
 * branding manifest sets the height in px, else the logo is 36px tall.
 */
const BrandLogo: React.FC<BrandLogoProps> = ({ brandedOnly = false, className }) => {
  const { manifest } = useBranding();
  const light = manifest.logo.light ?? manifest.logo.dark;
  const dark = manifest.logo.dark ?? manifest.logo.light;
  if (brandedOnly && !light && !dark) return null;

  // The height is for branded logos; the built-in square icon keeps its own size.
  const height = light || dark ? manifest.logo.height : undefined;
  const style = height ? { height: `${height}px` } : undefined;
  const sizing = (branded: string | undefined) =>
    clsx(!height && 'h-9', 'shrink-0', branded ? 'w-auto max-w-[10rem] object-contain' : 'w-9');
  const alt = manifest.logo.alt ?? '';

  return (
    <>
      <img
        src={light ? brandingAssetUrl(light) : logoOnLight}
        alt={alt}
        style={style}
        className={clsx(sizing(light), 'dark:hidden', className)}
      />
      <img
        src={dark ? brandingAssetUrl(dark) : logoOnDark}
        alt={alt}
        style={style}
        className={clsx(sizing(dark), 'hidden dark:block', className)}
      />
    </>
  );
};

export default BrandLogo;
