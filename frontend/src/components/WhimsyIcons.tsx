import React from 'react';

export const RainbowDuckIcon: React.FC<{ className?: string }> = ({ className = 'w-5 h-5' }) => (
  <svg viewBox="0 0 32 32" fill="none" className={className} aria-hidden="true">
    <path
      d="M7 18c0-4.4 3.6-8 8-8 3.2 0 6 1.9 7.3 4.7.5 1.1 1.6 1.8 2.8 1.8h1.4c1.1 0 1.8 1.2 1.1 2.1-1.3 1.7-3.4 2.9-5.8 2.9H11c-2.2 0-4-1.6-4-3.5Z"
      fill="#F59E0B"
    />
    <path d="M9 17.5c2.2-2.8 6.4-3.2 9.4-.8 1.4 1.1 3.3 1.5 5.1 1.1" stroke="#EF4444" strokeWidth="2.2" strokeLinecap="round" />
    <path d="M10.5 20.5c2.5-1.8 6.2-1.8 9 0" stroke="#1F883D" strokeWidth="2.2" strokeLinecap="round" />
    <circle cx="19.5" cy="13.5" r="1.3" fill="#1F2328" />
    <path d="M23.8 14.5l4.2-.8c.7-.1 1 .8.4 1.2l-3.2 1.9" fill="#FB923C" />
  </svg>
);

export const RepoCatMascot: React.FC<{ className?: string }> = ({ className = 'w-28 h-24' }) => (
  <svg viewBox="0 0 140 110" fill="none" className={className} aria-hidden="true">
    {/* Floating pixel sparkles */}
    <rect x="14" y="20" width="8" height="8" rx="1.5" fill="#1F883D" />
    <rect x="25" y="10" width="6" height="6" rx="1" fill="#F59E0B" />
    <rect x="10" y="36" width="6" height="6" rx="1" fill="#A855F7" />
    <rect x="118" y="18" width="8" height="8" rx="1.5" fill="#0969DA" />
    <rect x="108" y="8" width="6" height="6" rx="1" fill="#EC4899" />
    <rect x="122" y="35" width="6" height="6" rx="1" fill="#1F883D" />

    {/* Cat / Octo-bot head */}
    <path
      d="M42 42 L48 22 L62 34 H78 L92 22 L98 42 C104 49 106 60 104 72 C101 88 88 96 70 96 C52 96 39 88 36 72 C34 60 36 49 42 42 Z"
      fill="#1F2328"
    />
    {/* Inner face screen */}
    <rect x="46" y="45" width="48" height="36" rx="16" fill="#FFFFFF" stroke="#1F883D" strokeWidth="2.5" />
    {/* Cute eyes */}
    <ellipse cx="59" cy="61" rx="4.2" ry="5.5" fill="#1F2328" />
    <ellipse cx="81" cy="61" rx="4.2" ry="5.5" fill="#1F2328" />
    <circle cx="57.5" cy="59" r="1.5" fill="#FFFFFF" />
    <circle cx="79.5" cy="59" r="1.5" fill="#FFFFFF" />
    {/* Rosy cheeks & smile */}
    <circle cx="52" cy="68" r="3" fill="#BBF7D0" />
    <circle cx="88" cy="68" r="3" fill="#BBF7D0" />
    <path d="M65 69 Q70 74 75 69" stroke="#1F883D" strokeWidth="2.2" strokeLinecap="round" fill="none" />
    {/* Little green sprout antenna */}
    <path d="M70 34 V24" stroke="#1F883D" strokeWidth="2.4" strokeLinecap="round" />
    <path d="M70 24 C70 18 78 16 80 21 C76 24 72 25 70 24 Z" fill="#1F883D" />
  </svg>
);

export const LittleSproutIcon: React.FC<{ className?: string }> = ({ className = 'w-4 h-4' }) => (
  <svg viewBox="0 0 24 24" fill="none" className={className} aria-hidden="true">
    <path d="M12 20V11" stroke="#1F883D" strokeWidth="2" strokeLinecap="round" />
    <path d="M12 12C12 7.5 16.5 5 20 6C19.5 10.5 16.5 13 12 12Z" fill="#1F883D" />
    <path d="M12 14C12 10.5 8 8 4.5 9C5 13 8 15 12 14Z" fill="#2DA44E" />
  </svg>
);

export const PixelSparkleIcon: React.FC<{ className?: string }> = ({ className = 'w-4 h-4' }) => (
  <svg viewBox="0 0 24 24" fill="none" className={className} aria-hidden="true">
    <path
      d="M12 2L14.2 9.8L22 12L14.2 14.2L12 22L9.8 14.2L2 12L9.8 9.8L12 2Z"
      fill="#1F883D"
    />
    <rect x="18" y="3" width="3" height="3" rx="0.6" fill="#F59E0B" />
    <rect x="3" y="18" width="3" height="3" rx="0.6" fill="#0969DA" />
  </svg>
);
