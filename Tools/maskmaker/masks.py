"""The built-in masks. All four are original designs."""
MASKS = {
    'bori': dict(name='보리', color='#F2C48D', style='bob', eye='round', mouth='smile', skin='#fde4d6', blush=(.96, .52, .47),
                 iris=('#5a2c14', '#b5682a', '#f6c566'), lash='#2a1712', mouthc='#a5483f',
                 brow=dict(c='#7a4a30', pts=[(-1.9, 4.35), (-.4, 5.0), (1.3, 5.0), (2.9, 4.2)]),
                 hair=('#7d4a2d', '#c08a5c'), seed=3,
                 fringe=[(-46, 1.2, 2.6, -8), (-33, 3.5, 3.0, -6), (-19, 4.6, 3.0, -4), (-5, 3.0, 2.8, 6), (9, 4.7, 3.0, 5), (23, 4.1, 3.0, 5), (36, 3.0, 2.8, 7), (47, 1.0, 2.4, 8)]),
    'seola': dict(name='설아', color='#CBC6EA', style='long', eye='calm', mouth='calm', skin='#fde8df', blush=(.95, .54, .56), blushk=.42,
                  iris=('#2b2a6b', '#6a6fd0', '#c9d4ff'), lash='#23202f', mouthc='#a34e57',
                  brow=dict(c='#a9a3bd', w=.85, pts=[(-1.9, 3.95), (-.3, 4.35), (1.5, 4.3), (3.0, 3.6)]),
                  hair=('#9b95aa', '#dbd7e4'), spec=(.09, 110, -.07, .20, 26, .11), seed=11),
    'yuja': dict(name='유자', color='#FFD75E', style='tails', eye='droopy', mouth='open', skin='#fee3d2', blush=(.98, .50, .40), ticks=True,
                 iris=('#1f5a34', '#4fa556', '#cdea8f'), lash='#3a2413', mouthc='#a9473a',
                 brow=dict(c='#b98a3a', pts=[(-1.9, 4.5), (-.4, 5.05), (1.3, 4.85), (2.9, 3.9)]),
                 hair=('#b87a33', '#ecc07a'), seed=23,
                 fringe=[(-45, 1.4, 2.6, -14), (-31, 3.6, 3.0, -14), (-16, 4.8, 3.0, -12), (-3, 5.4, 2.6, -8), (11, 4.0, 3.0, 12), (25, 4.3, 3.0, 12), (38, 2.8, 2.8, 12), (48, .8, 2.3, 10)]),
    'noeul': dict(name='노을', color='#FFA873', style='plush', hair=('#c9621f', '#f09a4a'), spec=(.05, 60, -.05, .16, 14, .10), seed=7),
}
